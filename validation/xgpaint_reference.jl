# XGPaint.jl reference for `narcissus.fields.extragalactic` (validation/validate_extragalactic.py).
#
# Reads a halo catalog (`pos` (N, 3) in comoving Mpc, `mass` (N,) in solar masses) from an .npz,
# draws XGPaint's Planck 2013 CIB and Sehgal radio sources on it, paints HEALPix maps, and writes the
# drawn sources, their fluxes, the maps and the timings to another .npz.
#
#   julia --project=<env with XGPaint, Healpix, NPZ> validation/xgpaint_reference.jl halos.npz out.npz nside
#
# XGPaint's CIB `generate_sources` does not return satellite subhalo masses, so `process_sats_m!` below
# repeats its `process_sats!` (serially) and also records them and the satellite counts.

using XGPaint, Healpix, NPZ, Random
import XGPaint: AbstractCIBModel, Cosmology, sigma_cen, z_evo, m2r, mz2c, random_phi, random_theta

# XGPaint 0.4.0's `threaded_rand!(arr)` forwards a `chunksize` keyword that its two-argument method does
# not accept, so its radio `generate_sources` fails; fill the uniforms serially instead.
@eval XGPaint threaded_rand!(arr::Array{T,1}; chunksize=4096) where {T} = Random.rand!(arr)

function process_sats_m!(model::AbstractCIBModel{T}, cosmo, res; interp, hp_ind_sat, dist_sat,
        redshift_sat, theta_sat, phi_sat, lum_sat, m_sat_out, cumsat, halo_mass, halo_pos,
        redshift_cen, n_sat_bar, n_sat_bar_result) where T
    for i_halo in eachindex(halo_mass)
        r_cen = m2r(halo_mass[i_halo], cosmo)
        c_cen = mz2c(halo_mass[i_halo], redshift_cen[i_halo], cosmo)
        for j in 1:n_sat_bar_result[i_halo]
            i_sat = cumsat[i_halo] + j
            log_msat_inner = max(log(rand(T)), T(-7.0))
            r_sat = r_cen * interp.c_lnm2r(c_cen, log_msat_inner) * T(200.0^(-1.0 / 3.0))
            m_sat = interp.muofn(rand(T) * n_sat_bar[i_halo]) * halo_mass[i_halo]
            phi = random_phi(T)
            theta = random_theta(T)
            x = halo_pos[1, i_halo] + r_sat * sin(theta) * cos(phi)
            y = halo_pos[2, i_halo] + r_sat * sin(theta) * sin(phi)
            z = halo_pos[3, i_halo] + r_sat * cos(theta)
            dist_sat[i_sat] = sqrt(x^2 + y^2 + z^2)
            redshift_sat[i_sat] = interp.r2z(dist_sat[i_sat])
            theta_sat[i_sat], phi_sat[i_sat] = Healpix.vec2ang(x, y, z)
            m_sat_out[i_sat] = m_sat
            lum_sat[i_sat] = sigma_cen(m_sat, model) * z_evo(redshift_sat[i_sat], model)
            hp_ind_sat[i_sat] = Healpix.vec2pixRing(res, x, y, z)
        end
    end
end

function cib_sources_with_masses(model::AbstractCIBModel{T}, cosmo, halo_pos, halo_mass) where T
    N = length(halo_mass)
    interp = XGPaint.get_interpolators(model, cosmo, minimum(halo_mass), maximum(halo_mass))
    res = Resolution(model.nside)
    hp_ind_cen = Array{Int64}(undef, N); lum_cen = Array{T}(undef, N); redshift_cen = Array{T}(undef, N)
    theta_cen = Array{T}(undef, N); phi_cen = Array{T}(undef, N); dist_cen = Array{T}(undef, N)
    n_sat_bar = Array{T}(undef, N); n_sat_bar_result = Array{Int32}(undef, N)
    XGPaint.process_centrals!(model, cosmo, res; interp, hp_ind_cen, dist_cen, redshift_cen, theta_cen,
        phi_cen, lum_cen, n_sat_bar, n_sat_bar_result, halo_pos, halo_mass)
    cumsat = XGPaint.generate_subhalo_offsets(n_sat_bar_result)
    S = cumsat[end]
    hp_ind_sat = Array{Int64}(undef, S); lum_sat = Array{T}(undef, S); redshift_sat = Array{T}(undef, S)
    theta_sat = Array{T}(undef, S); phi_sat = Array{T}(undef, S); dist_sat = Array{T}(undef, S)
    m_sat = Array{T}(undef, S)
    process_sats_m!(model, cosmo, res; interp, hp_ind_sat, dist_sat, redshift_sat, theta_sat, phi_sat,
        lum_sat, m_sat_out=m_sat, cumsat, halo_mass, halo_pos, redshift_cen, n_sat_bar, n_sat_bar_result)
    return (hp_ind_cen=hp_ind_cen, lum_cen=lum_cen, redshift_cen=redshift_cen, theta_cen=theta_cen,
        phi_cen=phi_cen, dist_cen=dist_cen, hp_ind_sat=hp_ind_sat, lum_sat=lum_sat,
        redshift_sat=redshift_sat, theta_sat=theta_sat, phi_sat=phi_sat, dist_sat=dist_sat,
        m_sat=m_sat, n_sat_bar=n_sat_bar, n_sat=n_sat_bar_result, N_cen=N, N_sat=S)
end

function main(infile, outfile, nside)
    Random.seed!(1234)
    d = npzread(infile)
    pos = permutedims(Float64.(d["pos"]))  # (3, N)
    mass = Float64.(d["mass"])
    cosmo = get_cosmology(Float64; h=0.68, OmegaM=0.31)
    out = Dict{String,Any}()
    freqs = [143.0, 150.0, 545.0]

    # CIB
    cib = CIB_Planck2013{Float64}(nside=nside)
    cib_sources_with_masses(cib, cosmo, pos[:, 1:1000], mass[1:1000])  # compile
    t = @elapsed src = cib_sources_with_masses(cib, cosmo, pos, mass)
    out["cib_time_sources"] = t
    for k in (:lum_cen, :redshift_cen, :theta_cen, :phi_cen, :dist_cen, :lum_sat, :redshift_sat, :theta_sat,
              :phi_sat, :dist_sat, :m_sat, :n_sat_bar, :n_sat, :hp_ind_cen, :hp_ind_sat)
        out["cib_" * String(k)] = getfield(src, k)
    end
    m = HealpixMap{Float64,RingOrder}(nside)
    fc = Array{Float64}(undef, src.N_cen); fs = Array{Float64}(undef, src.N_sat)
    XGPaint.paint!(m, 143e9, cib, src, fc, fs)
    for nu in freqs
        t = @elapsed XGPaint.paint!(m, nu * 1e9, cib, src, fc, fs)
        tag = string(Int(nu))
        out["cib_time_paint_$tag"] = t
        out["cib_map_$tag"] = copy(m.pixels)
        out["cib_flux_cen_$tag"] = copy(fc)
        out["cib_flux_sat_$tag"] = copy(fs)
    end

    # radio
    radio = Radio_Sehgal2009{Float64}(nside=nside)
    generate_sources(radio, cosmo, pos[:, 1:1000], mass[1:1000]; verbose=false)  # compile
    t = @elapsed rs = generate_sources(radio, cosmo, pos, mass; verbose=false)
    out["radio_time_sources"] = t
    for k in (:redshift, :halo_mass, :θ, :ϕ, :dist, :nsources_I, :nsources_II, :a_coeff_I, :a_coeff_II,
              :L_I_151, :L_II_151, :cosθ_I, :cosθ_II)
        v = getfield(rs, k)
        out["radio_" * replace(String(k), "θ" => "theta", "ϕ" => "phi")] = v isa AbstractMatrix ? permutedims(v) : v
    end
    for nu in freqs
        t = @elapsed fl = XGPaint.paint!(m, nu * 1e9, radio, rs; return_fluxes=true)
        tag = string(Int(nu))
        out["radio_time_paint_$tag"] = t
        out["radio_map_$tag"] = copy(m.pixels)
        out["radio_flux_I_$tag"] = fl[1]
        out["radio_flux_II_$tag"] = fl[5]
    end

    # the luminosity function's inverse CDF on a grid of uniforms
    u = collect(range(1e-4, 1 - 1e-4, length=2001))
    lf1 = similar(u); lf2 = similar(u)
    XGPaint.sehgal_LF!(lf1, radio.I_m, radio.I_n, radio.I_L_b, radio.I_L_min, u)
    XGPaint.sehgal_LF!(lf2, radio.II_m, radio.II_n, radio.II_L_b, radio.II_L_min, u)
    out["lf_u"] = u; out["lf_I"] = lf1; out["lf_II"] = lf2

    out["threads"] = Threads.nthreads()
    npzwrite(outfile, out)
end

# With a fourth argument, a seed: only the CIB maps at 143 and 545 GHz and the 150 GHz radio map of
# sources below 5 mJy, for an ensemble of XGPaint draws.
function maps_only(infile, outfile, nside, seed)
    Random.seed!(seed)
    d = npzread(infile)
    pos = permutedims(Float64.(d["pos"]))
    mass = Float64.(d["mass"])
    cosmo = get_cosmology(Float64; h=0.68, OmegaM=0.31)
    out = Dict{String,Any}()
    cib = CIB_Planck2013{Float64}(nside=nside)
    src = cib_sources_with_masses(cib, cosmo, pos, mass)
    m = HealpixMap{Float64,RingOrder}(nside)
    fc = Array{Float64}(undef, src.N_cen); fs = Array{Float64}(undef, src.N_sat)
    for nu in (143.0, 545.0)
        XGPaint.paint!(m, nu * 1e9, cib, src, fc, fs)
        out["cib_map_$(Int(nu))"] = copy(m.pixels)
    end
    radio = Radio_Sehgal2009{Float64}(nside=nside)
    rs = generate_sources(radio, cosmo, pos, mass; verbose=false)
    fl = XGPaint.paint!(m, 150e9, radio, rs; return_fluxes=true)
    out["radio_flux_150"] = vcat(fl[1], fl[5])
    out["radio_theta"] = vcat(fl[3], fl[7])
    out["radio_phi"] = vcat(fl[4], fl[8])
    npzwrite(outfile, out)
end

if length(ARGS) == 4
    maps_only(ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]))
else
    main(ARGS[1], ARGS[2], parse(Int, ARGS[3]))
end

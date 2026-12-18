# LimberJack.jl on the N5K problem, called by bench_spectra.py (--code limberjack).
# Usage: julia bench_spectra_limberjack.jl <N5K dir> <output npz>
# Writes the 15 x 15 x n_ell spectra and the steady-state and first-call times of a data
# vector, then attempts the ForwardDiff Jacobian over the 10 biases; LimberJack allocates its
# integrands with the cosmology's number type, so derivatives with respect to tracer
# parameters alone fail (t_jac = NaN), and need a dual-number cosmology.
using LimberJack, NPZ, ForwardDiff, Interpolations

n5k, out = ARGS[1], ARGS[2]
pk = npzread(joinpath(n5k, "input", "pk.npz"))
dn = npzread(joinpath(n5k, "input", "dNdzs_fullwidth.npz"))
bias = [1.376695, 1.451179, 1.528404, 1.607983, 1.689579, 1.772899, 1.857700, 1.943754, 2.030887, 2.118943]
ells = Float64.(unique(floor.(Int, exp10.(range(log10(2), log10(2000), length=128)))))

c = Cosmology(Ωm=0.3156, Ωb=0.0492, h=0.6727, ns=0.9645, σ8=0.831, z_max=3.5, nz=500, nk=500, pk_mode=:linear)
# LimberJack's own P(k) replaced by the N5K table (k in 1/Mpc, P in Mpc^3)
pk_table = linear_interpolation((log.(pk["k"]), pk["z"]), log.(permutedims(pk["pk_nl"])); extrapolation_bc=Line())
cosmo = Cosmology(c.settings, c.cpar, c.chi, c.z_of_chi, c.t_of_z, c.chi_max, c.chi_LSS, c.Dz, c.fs8z, c.PkLz0, pk_table)

function spectra(p)
    b, dz = p[1:10], p[11:25]
    tr = Any[NumberCountsTracer(cosmo, dn["z_cl"] .+ dz[i], dn["dNdz_cl"][:, i]; b=b[i]) for i in 1:10]
    append!(tr, [WeakLensingTracer(cosmo, dn["z_sh"] .+ dz[10 + i], dn["dNdz_sh"][:, i]) for i in 1:5])
    cl = Array{eltype(p)}(undef, 15, 15, length(ells))
    for i in 1:15, j in i:15
        c = angularCℓs(cosmo, tr[i], tr[j], ells)
        cl[i, j, :] = c
        cl[j, i, :] = c
    end
    return cl
end

p0 = vcat(bias, zeros(15))
t_first = @elapsed cl = spectra(p0)
t_run = minimum([@elapsed spectra(p0) for _ in 1:3])
jac(b) = ForwardDiff.jacobian(q -> vec(spectra(vcat(q, zeros(eltype(q), 15)))), b)
t_jac_first, t_jac = NaN, NaN
try
    global t_jac_first = @elapsed jac(bias)
    global t_jac = minimum([@elapsed jac(bias) for _ in 1:2])
catch err
    println("Jacobian failed: ", sprint(showerror, err)[1:min(end, 200)])
end
npzwrite(out, Dict("cl" => cl, "t_first" => t_first, "t_run" => t_run, "t_jac_first" => t_jac_first, "t_jac" => t_jac))
println("LimberJack: first $(t_first) s, run $(t_run) s, jacobian $(t_jac) s")

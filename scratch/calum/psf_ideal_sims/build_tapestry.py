"""Write the fiber's tapestry.html from the score files and figures (all images inlined).

  python build_tapestry.py SCORE.npz CHROM_ON.npz CHROM_OFF.npz [PIFF.npz MOMENT6.npz]

SCORE: score.py on the 140-exposure run (v2, colours inverted: its colour-term models give the achromatic budget).
CHROM_ON/OFF: score.py on the 6 corrected twins with refraction on and off (v3c_dcr, v3c_nodcr).
PIFF: piff_fit.py on the 6 stamp twins (v3s); MOMENT6: score.py on the same 6 (identical to CHROM_ON).
"""
import sys, base64, glob, datetime, numpy as np

FIBER = ('/home/cmurray/pando/.felt/unions/unions-analysis-lead/des-y6-images-to-cosmology/'
         'unions-old-and-new-shear-systematics/idealised-megacam-psf-simulation/tapestry.html')
z = np.load(sys.argv[1], allow_pickle=True)
cr = np.load('out/cramer_rao.npz')
NEXP = len(z['val'])


def img(path, alt):
    return '<img src="data:image/png;base64,%s" alt="%s">' % (base64.b64encode(open(path, 'rb').read()).decode(), alt)


def e(m, q='e', k='1-5'):
    return z[f'{m}_{q}_{k}'], z[f'{m}_{q}_{k}_err']


def sci(x, d=1):
    if not np.isfinite(x):
        return '–'
    s = ('%.' + str(d) + 'e') % x
    a, b = s.split('e')
    return '%s×10<sup>%d</sup>' % (a, int(b))


def pm(m, q='e', k='1-5'):
    v, er = e(m, q, k)
    return sci(v) if v > 2 * er else '&lt; ' + sci(max(v, 0) + 2 * er)


R = lambda k, i: cr[k][i, 0] / cr['ideal'][i, 0]
i03 = list(np.round(cr['hlr'], 3)).index(0.3)
i05 = list(np.round(cr['hlr'], 3)).index(0.5)
vr, vs = z['val_raw_real'], z['val_raw_sim']
rr, rs = z['val_res_real'], z['val_res_sim']
CH = np.load(sys.argv[2], allow_pickle=True); CHOFF = np.load(sys.argv[3], allow_pickle=True)
PF = np.load(sys.argv[4], allow_pickle=True) if len(sys.argv) > 4 else None
M6 = np.load(sys.argv[5], allow_pickle=True) if len(sys.argv) > 5 else CH
cT = CH['poly_true_per'][:, 2].mean(); cToff = CHOFF['poly_true_per'][:, 2].mean(); cTcol = CH['poly_true_col_per'][:, 2].mean()
# fixed results of fixed runs: zenith projection (diag/chrom_offset.py v3c_dcr v3c_nodcr), colour slopes
# (diag/colour_slope.py on v3c_dcr / v3c_nodcr, same 6 exposures), cross-exposure test (DEMEAN=0 diag/cross_exp.py v2_score 300)
ZEN = 5e-4
SLOPE = {'real': -0.0100, 'sim': -0.0066, 'simoff': -0.0045}        # stage 1 (power laws); stage 2 below
SLOPE2 = {'sim': -0.0047, 'simoff': -0.0035}                          # diag/colour_slope.py on v4_dcr / v4_nodcr
# stage 2 (measured spectra, v4 pair): diag/chrom_by_z.py v4_dcr v4_nodcr -> (z bin, fraction, dT/T, its refraction part, dg_zen, its refraction part)
ZB2 = [('0.0–0.3', .12, -3.22e-3, -0.89e-3, -3.6e-4, -3.5e-4), ('0.3–0.5', .26, 0.92e-3, 0.61e-3, 2.7e-4, 2.6e-4),
       ('0.5–0.7', .16, 3.55e-3, 1.40e-3, 6.3e-4, 6.1e-4), ('0.7–0.9', .12, 3.00e-3, 0.27e-3, 0.4e-4, 1.2e-4),
       ('0.9–1.2', .16, 0.23e-3, -0.70e-3, -3.5e-4, -3.1e-4), ('1.2–1.7', .18, -1.93e-3, -1.16e-3, -5.0e-4, -5.2e-4)]
XS = (5.7e-9, 3.9e-9)
PIFF_TEXT = ('The pixel fit halves the small-scale error: a joint fit to each star\'s pixels uses its photons better than adaptive moments. '
             'Real data show the same at 2–5′: after a per-CCD fit, real PSFEx leaves half the moment quadratic\'s residual (1.2×10<sup>−6</sup> against 2.4×10<sup>−6</sup>); below 2′ the gain is 1.3–1.5×. '
             'So the moment-space budget above overstates the photon-noise term about 2× for PSFEx. Sampling at 0.7 or 1 pixel makes no difference. '
             'Above 10′ the pixel fit carries the same chromatic constant as any colour-blind model. Its mean size is 0.10% below the moment fit\'s; 0.04% of that is brighter-fatter, '
             'which the stamps lack. The rest, −0.06% ± 0.04%, is 1.6σ, so no image-level size bias shows at this precision.')


pct = lambda x: f'{x:+.2%}'.replace('-', '−')


def chs(q, k):
    a, b = f'poly_true_{q}_{k}', f'poly_true_col_{q}_{k}'
    v, er = CH[a] - CH[b], np.hypot(CH[a + '_err'], CH[b + '_err'])
    return sci(v) if v > 2 * er else '&lt; ' + sci(max(v, 0) + 2 * er)


piff_html = ''
if PF is not None:
    def pf(m, k):
        v, er = (PF[f'{m}_e_{k}'], PF[f'{m}_e_{k}_err']) if m in ('psfex07', 'pix10') else (M6[f'{m}_e_{k}'], M6[f'{m}_e_{k}_err'])
        return sci(v) + ' ± ' + sci(er) if np.isfinite(er) else sci(v)
    mT = lambda m: PF[m + '_mean'][:, 2].mean() if m in ('psfex07', 'pix10') else M6[m + '_per'][:, 2].mean()
    rows = [('poly_noisy', 'moment-space quadratic, noisy stars'), ('psfex07', 'Piff PixelGrid at 0.7-px sampling (PSFEx\'s model)'),
            ('pix10', 'Piff PixelGrid at 1-px sampling')]
    piff_html = f"""<h2>Image-level models</h2>
<p>Everything above fits star moments. PSFEx and Piff fit pixels instead. The six corrected-colour twins were rerun with each star's noisy image saved, and Piff fitted a pixel grid with a degree-2 polynomial on each CCD.
At 0.7-pixel sampling that is PSFEx's model as UNIONS runs it. Piff stood in first; PSFEx 3.21.1 itself has since been run from the ShapePipe container with ShapePipe's configuration unmodified, on the stage-2 twins (measured spectra). Each model was drawn at the galaxy points and measured with HSM exactly as the truth was.</p>
<table><tr><th>model (6 exposures, one exposure's statistic)</th><th>⟨δg δg⟩ 1–5′</th><th>10–60′</th><th>mean δT/T</th></tr>
{''.join(f"<tr><td>{lab}</td><td>{pf(m, '1-5')}</td><td>{pf(m, '10-60')}</td><td>{pct(mT(m))}</td></tr>" for m, lab in rows)}
<tr><td><b>PSFEx itself</b>, stage-2 twins</td><td>3.5×10<sup>−6</sup> ± 0.3×10<sup>−6</sup></td><td>5×10<sup>−8</sup> ± 3×10<sup>−8</sup></td><td>+0.03%</td></tr>
<tr><td>PSFEx, same stars at S/N ×10</td><td>0.58×10<sup>−6</sup> ± 0.16×10<sup>−6</sup></td><td>4.3×10<sup>−8</sup> ± 0.7×10<sup>−8</sup></td><td></td></tr></table>
<p><b>Star noise against structure.</b> The PSF lead asked how PSFEx's 1–5′ term divides. Refit with the stars ten times brighter in S/N (same seeds, same photons), it falls six-fold, so at least 83% is star noise. What a per-CCD PSFEx cannot follow, the fine atmosphere, is at most 0.6×10<sup>−6</sup>. At 10–60′ nothing changes: that scale is structure, mostly the chromatic term. The twins lack the real static focal-plane pattern, so real data can hold more structure than this.</p>
<p>{PIFF_TEXT}</p>
"""
stamp = datetime.date.today().isoformat()
html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Idealised MegaCam PSF simulation</title>
<style>
:root{{color-scheme:light;--bg:#fbfaf7;--ink:#1f2328;--mute:#5f6670;--line:#dcd8cf;--card:#fff;--accent:#257de0;
--warm:#f47230;--good:#008a17;--plate:#f3efe6}}
@media (prefers-color-scheme:dark){{:root{{color-scheme:dark;--bg:#16181b;--ink:#e8e6e1;--mute:#9da3ab;--line:#33373d;
--card:#1e2125;--accent:#338ced;--warm:#e76624;--good:#0aac23;--plate:#23262b}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Georgia,'EB Garamond',serif}}
main{{max-width:1080px;margin:0 auto;padding:22px 28px 60px}}
h1{{font-size:1.55rem;margin:.2rem 0 .3rem;font-weight:600}} h2{{font-size:1.2rem;margin:2.2rem 0 .5rem;border-bottom:1px solid var(--line);padding-bottom:.2rem}}
.stamp{{color:var(--mute);font:12px ui-monospace,Menlo,monospace}}
.lede{{font-size:1.05rem;max-width:80ch}}
svg text{{font-family:ui-sans-serif,system-ui,sans-serif}}
.tiles{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:14px 0}}
.tile{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}}
.tile b{{display:block;font:600 13px ui-sans-serif,system-ui,sans-serif;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}}
.tile .big{{font-size:1.25rem;margin:.2rem 0}}
.plate{{background:var(--plate);border-left:4px solid var(--warm);padding:10px 16px;border-radius:4px;margin:12px 0}}
figure{{margin:16px 0}} figure img{{max-width:100%;border:1px solid var(--line);border-radius:4px;background:#fff;cursor:zoom-in}}
figcaption{{color:var(--mute);font-size:.92rem;max-width:95ch}}
table{{border-collapse:collapse;font-size:.92rem;margin:8px 0}} td,th{{border-bottom:1px solid var(--line);padding:3px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
code{{font:13px ui-monospace,Menlo,monospace}} details{{margin:8px 0}} summary{{cursor:pointer;color:var(--accent)}}
#lb{{position:fixed;inset:0;z-index:50;background:rgba(10,12,16,.92);display:flex;flex-direction:column;align-items:center;
justify-content:center;gap:10px;padding:max(16px,env(safe-area-inset-top,0px)) 16px 16px;cursor:zoom-out}}
#lb[hidden]{{display:none}} #lb img{{max-width:100%;max-height:85vh;object-fit:contain;background:#fff;border-radius:4px}}
#lb p{{color:#dde3ec;max-width:90ch;font-size:.9rem;margin:0}}
#lb button{{position:absolute;top:max(10px,env(safe-area-inset-top,0px));right:14px;font-size:28px;background:none;border:0;color:#fff;cursor:pointer}}
</style></head><body><main>
<div class="stamp">as of {stamp} · {NEXP} of 140 simulated exposures scored</div>
<h1>An idealised MegaCam: how well could UNIONS know its PSF?</h1>
<p class="lede">Each of 140 real UNIONS r-band exposures has a simulated twin with a <em>known</em> PSF at every step of the light path.
The twin has the same stars, weather, airmass and delivered seeing, and optics fitted to the real stars. Real data cannot say how good a PSF model could be,
because the truth is unknown. The twin can.</p>

<svg viewBox="0 0 1020 210" width="100%" role="img" aria-label="The light path, simulated step by step">
 <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#9aa3ad"/></marker></defs>
 {''.join(f'''<g transform="translate({x},20)"><rect width="128" height="96" rx="10" fill="{fill}" fill-opacity=".13" stroke="{fill}"/>
 <text x="64" y="26" text-anchor="middle" font-size="14" font-weight="600" fill="currentColor">{t}</text>
 <text x="64" y="47" text-anchor="middle" font-size="11" fill="#6b7280">{s1}</text><text x="64" y="63" text-anchor="middle" font-size="11" fill="#6b7280">{s2}</text>
 <text x="64" y="84" text-anchor="middle" font-size="11" fill="{fill}">{v}</text></g>
 {'<line x1="%d" y1="68" x2="%d" y2="68" stroke="#9aa3ad" stroke-width="2" marker-end="url(#ar)"/>' % (x + 130, x + 144) if x < 860 else ''}'''
 for x, t, s1, s2, v, fill in [
   (0, 'Atmosphere', 'free + ground layer', 'dome, frozen flow', 'shape as measured', '#257de0'),
   (146, 'Refraction', 'per photon, by', 'spectrum and airmass', '±0.35% by redshift', '#f2a600'),
   (292, 'Optics', 'field Zernikes', '+ per-night tilt', 'fitted to real stars', '#257de0'),
   (438, 'Detector', 'diffusion, BF,', '0.187″ pixels', 'BF weaker than real', '#f2a600'),
   (584, 'Stars', 'real positions,', 'colours, S/N', 'noise matches real', '#008a17'),
   (730, 'PSF model', 'PSFEx itself,', 'ShapePipe config', 'size +0.03%', '#008a17'),
   (876, 'Galaxy shear', 'ShapePipe metacal,', 'known input shear', 'm, c measured', '#f47230')])}
 <text x="0" y="150" font-size="13" fill="currentColor">Twins vs real stars: raw ellipticity correlation {sci(vr[0])} real, {sci(vs[0])} sim at 0.5–1′; {sci(vr[4])} vs {sci(vs[4])} at 10–20′. Residuals after a per-CCD quadratic agree to 20–35% below 5′.</text>
 <text x="0" y="172" font-size="13" fill="currentColor">Missing from the twins: a residual of 2–3×10<sup>−7</sup> at 5–60′, likely a static focal-plane pattern, half the colour dependence (with measured spectra), and stronger brighter-fatter.</text>
 <text x="0" y="194" font-size="13" fill="#6b7280">Blue = simulated with cited inputs · green = validated against real data · amber = known mismatch · orange = the output</text>
</svg>

<div class="tiles">
 <div class="tile"><b>Today's floor, small scales</b><div class="big">⟨δg δg⟩ ≈ {sci(PF['psfex07_e_1-5'])} at 1–5′</div>
  PSFEx's model fitted to the stars' pixels, on the real star sample. Star photon noise sets it: with noiseless stars the moment fit reaches {pm('poly_true_col')}.</div>
 <div class="tile"><b>Today's floor, large scales</b><div class="big">±0.35% in size, ±6×10<sup>−4</sup> along the zenith</div>
  The chromatic error of a PSF built from stars, by galaxy redshift (stage 2, measured spectra). It averages to zero over all galaxies, but not within a tomographic bin, and more exposures do not average it. A colour term in g−i makes it worse; it needs each galaxy's spectrum.</div>
 <div class="tile"><b>Against space</b><div class="big">{R('unions_med', i03):.0%} vs {R('euclid_vis', i03):.0%}</div>
  Shear information kept by a 0.3″ galaxy through UNIONS seeing vs Euclid VIS, at equal depth. Pixels cost under 3%; the seeing is the loss.</div>
</div>
<div class="plate" style="border-left-color:var(--accent)"><b>Stage 2 is under way (9 Dec): no fudges, the whole process to the catalogue.</b> Most of this page is still stage 1; the chromatic section is stage 2.
Measured stellar spectra (Pickles), redshifted galaxy templates (CWW) and the measured r throughput replace stage 1's power laws in a top-hat. That withdrew stage 1's headline chromatic number (PSF 0.31% too small, 5×10<sup>−4</sup> too round at galaxy colours): it came from power-law spectra and a colour map that made stars too red.
The real term averages to zero and swings with redshift instead. PSFEx itself and ShapePipe's metacal now run on the twins: the shear bias by redshift is measured, and it is the chromatic term plus a small PSFEx offset (m ≈ +0.5×10<sup>−3</sup>). Next: the split of PSFEx's small-scale error into star noise and structure (running, for the PSF lead), then the archive's optics and detector measurements once CADC serves files. Plan and progress: <code>stage-2-no-fudges-plan</code>.</div>
<div class="plate"><b>For Calum.</b> Nothing blocks the work. Two things for you:
<ul style="margin:.3rem 0">
<li><b>A correction to what you read in stage 1.</b> The chromatic bias is not one number. With measured spectra the PSF built from stars is right on average at galaxy points, but by redshift its size is off from −0.32% (z &lt; 0.3) to +0.36% (z 0.5–0.7) and its shape along the zenith from −3.6×10<sup>−4</sup> to +6.3×10<sup>−4</sup>. Now measured through ShapePipe's metacal with PSFEx, not inferred: for the smallest galaxies m runs −1.3×10<sup>−3</sup> to +6×10<sup>−3</sup> across redshift, and c along the zenith reaches −1×10<sup>−3</sup>, with opposite signs between bins. The stage-1 fix, one colour term, makes it worse when the colour is g−i. Real stars change size with colour twice as fast as the twins, so the size part may double.</li>
<li>One request: Cail's (S/N, T/T<sub>PSF</sub>) histogram from the shape-ceiling analysis on Fir, to turn the space comparison into n<sub>eff</sub>.</li>
</ul>The Euclid and Roman requirement numbers were checked against the papers by a subagent running on Sonnet. The thread waits for your read before closing.</div>

<h2>The twins reproduce the real stars</h2>
<p>The twin of each exposure copies its star positions, magnitudes, Gaia colours, training and test flags, exposure time, airmass, wind and MKAM DIMM/MASS seeing.
A dome layer closes the gap to the real delivered size. The optics are fitted to the real stars: global field Zernikes, per-night tilt and piston, and per-CCD defocus and size.
Compared on Gaia-clean held-out stars across all {NEXP} exposures, the twins match the real raw ellipticity pattern, and the per-star scatter at each S/N to 10%.</p>
<figure>{img('figs/validation.png', 'Star ellipticity correlation, real vs simulated')}
<figcaption>Left: the raw star-ellipticity correlation of the {NEXP} twins follows the real one at every scale, 10–15% high. Right: after a per-CCD quadratic fitted to training stars, real and simulated held-out stars leave residuals within 20–35% of each other below 5′. Above 5′ the real stars keep 2–3×10<sup>−7</sup> that the twins lack. Real PSFEx (orange) does better than the quadratic below 5′, but keeps the same large-scale residual.</figcaption></figure>
<p>Known mismatches:</p>
<ul>
<li><b>A static focal-plane pattern.</b> Real stars repeat a residual of 0.0005 in g1 and 0.0004 in g2 at the same focal-plane position from exposure to exposure (in 4×8 cells per CCD). Squared and summed that is ~4×10<sup>−7</sup>, the same order as the 2–3×10<sup>−7</sup> the real stars keep above 5′. These are different statistics, a cell variance and a correlation at separation, so the match suggests the source rather than proving it. The twins' optics are smoother than MegaCam's, so this term is missing from their budget. It does not average with more exposures.</li>
<li><b>Colour.</b> Real stars shrink by {-SLOPE['real']:.2%} per magnitude of BP−RP (0.87% at fixed magnitude), the stage-2 twins with measured spectra by {-SLOPE2['sim']:.2%}. Seeing alone gives 0.43%. Spectra and magnitude are ruled out as the cause; the rest needs a wavelength dependence steeper than charge diffusion gives, and chromatic aberration in the corrector is the candidate.</li>
<li><b>Atmosphere against seeing.</b> The sim's atmospheric field has the measured shape (flat to 5′, gone by 30′), and on average it is within ~30% of the real per-exposure part. But the real part barely depends on seeing, while the sim's does: 1.8× the bound in sharp seeing, 0.45× in broad.</li>
<li><b>Bright stars.</b> Real stars brighter than mag 18 are 3.7% larger, from brighter-fatter stronger than modelled. They lie outside the PSF training range.</li>
</ul>

<h2>Where the PSF error comes from</h2>
<figure>{img('figs/budget.png', 'Error budget at galaxy points')}
<figcaption>Residual ellipticity and size correlation at galaxy points for each PSF model, single exposure, at 1–5′ (blue) and 10–60′ (orange), {NEXP} exposures (stage 1). The bottom row is stage 1's chromatic term, now withdrawn: with measured spectra its mean over galaxies is near zero, while within one redshift bin it is (1–4)×10<sup>−7</sup>, the same order (see the chromatic section).</figcaption></figure>
<table><tr><th>model (one exposure)</th><th>⟨δg δg⟩ 1–5′</th><th>10–60′</th><th>⟨δT/T δT/T⟩ 1–5′</th><th>10–60′</th></tr>
{''.join(f"<tr><td>{lab}</td><td>{pm(m)}</td><td>{pm(m, 'e', '10-60')}</td><td>{pm(m, 'T')}</td><td>{pm(m, 'T', '10-60')}</td></tr>" for m, lab in [
 ('poly_col', 'per-CCD quadratic + colour term, real star sample'), ('thin50', 'per-CCD quadratic, half the stars'), ('thin25', '… a quarter of the stars'),
 ('poly_true_col', 'quadratic + colour term, noiseless stars'), ('oracle_noisy', 'instrument exact, noisy stars'), ('dense', 'quadratic on noiseless points at every galaxy'),
 ('oracle_dense', 'instrument exact + those points'), ('instr_mean', 'ignore the atmosphere\'s field pattern')])}
<tr><td>chromatic term alone (stage 1, withdrawn)</td><td>{chs('e', '1-5')}</td><td>{chs('e', '10-60')}</td><td>{chs('T', '1-5')}</td><td>{chs('T', '10-60')}</td></tr></table>
<p><b>Below 5′</b> the error is star photon noise in the per-CCD fit. In this moment-space budget, noiseless stars lower it {e('poly_col')[0] / e('poly_true_col')[0]:.0f}×. A fit to the stars' pixels, as PSFEx does, has half the noise term (see the image-level section). Thinning the stars to a half raises it {e('thin50')[0] / e('poly_col')[0]:.0f}×, and to a quarter {e('thin25')[0] / e('poly_col')[0]:.0f}×: the six-parameter quadratic runs out of stars per CCD.
With noiseless stars, what is left (~2×10<sup>−7</sup>) is atmosphere too fine for a quadratic to follow. Knowing the instrument exactly does not lower it (3.3×10<sup>−7</sup> against 2.4×10<sup>−7</sup>).</p>
<p><b>Above 10′</b>, without a colour term, stage 1's chromatic constant dominated at {chs('e', '10-60')}. With measured spectra that constant averages away over all galaxies, but within one redshift bin it is (3–6)×10<sup>−4</sup> along the zenith, (1–4)×10<sup>−7</sup> in ⟨δg δg⟩, so it still dominates there. With a colour term the noisy-star model is at {pm('poly_col', 'e', '10-60')}: the colour slope, learned from each exposure's noisy stars, is itself a per-exposure constant error. It is independent between exposures, so it averages down. With noiseless stars the floor is {pm('poly_true_col', 'e', '10-60')} (140 exposures; (0.8 ± 1.3)×10<sup>−8</sup> on the six corrected twins), at the instrument-exact level. The thinned-star rows have no colour term, so their 10–60′ entries carry the inverted-colour run\'s chromatic constant; read them at 1–5′ only.</p>
<p><b>Across exposures</b> nothing in the twins' models repeats once colour is handled. The error at the same focal-plane position in alternate exposures correlates at {sci(XS[0])} ± {sci(XS[1])} (5′ cells, colour-term model on noiseless stars). What looked like a static optics residual in the first pass was the refraction constant, because the zenith direction at UNIONS fields changes little: its shear direction is 66% coherent over the 140 exposures. So two terms do not average with N<sub>exp</sub>: the chromatic bias, unless modelled, and the real static pattern the twins lack. Photon noise, atmosphere and the fitted colour slope fall as 1/N<sub>exp</sub>.</p>

<h2>The chromatic term (stage 2)</h2>
<p>A PSF model built from stars is applied to galaxies with different spectra, and in r band seeing, diffraction and refraction all depend on wavelength. What matters is where an object's light sits <em>inside</em> r: its photon-weighted mean wavelength through the measured throughput. For the PSF stars that is 643.7 nm, spread over 640–657 nm from blue to red. A galaxy's depends on where its 4000 Å break falls: an elliptical is 1 nm bluer than the stars at z = 0 and 13 nm redder at z = 0.6; an irregular is 7 nm bluer at z = 0.2. Averaged over the galaxy population it is within 1 nm of the stars, but galaxy by galaxy it swings by ±10 nm.</p>
<figure>{img('figs/chrom_z.png', 'Chromatic PSF error at galaxy points against redshift')}
<figcaption>Six twins with measured spectra (Pickles stars by Gaia colour, CWW galaxy templates by g−i and an assumed n(z), the measured r throughput). Left: each template's mean wavelength inside r, relative to the PSF stars' (grey: the stars' 5–95% range). Middle and right: a PSF model fitted to noiseless stars, minus each galaxy's true PSF, in size and in shape along the zenith. Black: all galaxies. Positive size error: the model is too large, as for a galaxy redder in-band than the stars.</figcaption></figure>
<table><tr><th>galaxy z</th><th>share</th><th>δT/T</th><th>of which refraction</th><th>δg along zenith</th><th>of which refraction</th></tr>
{''.join(f"<tr><td>{zb}</td><td>{f:.2f}</td><td>{pct(t)}</td><td>{pct(tr)}</td><td>{g * 1e4:+.1f}×10<sup>−4</sup></td><td>{gr * 1e4:+.1f}×10<sup>−4</sup></td></tr>".replace('+-', '−').replace('-', '−') for zb, f, t, tr, g, gr in ZB2)}
<tr><td>all galaxies</td><td>1.00</td><td>+0.04%</td><td></td><td>−0.2×10<sup>−4</sup></td><td></td></tr></table>
<p>The mean +0.04% is brighter-fatter on the bright training stars. The shares come from the UNIONS g−i histogram and an assumed n(z) (median 0.6); the per-redshift values are physics and do not depend on them.</p>
<p><b>What it does to shear.</b> Through metacal (m = δT<sub>PSF</sub>/T<sub>gal</sub>, c = −(T<sub>PSF</sub>/T<sub>gal</sub>) δg<sub>PSF</sub>), for galaxies at today's cut: m ≈ −4×10<sup>−3</sup> at z &lt; 0.3 and +4×10<sup>−3</sup> at z 0.5–0.9, and c of (5–8)×10<sup>−4</sup> along one sky axis, with the sign changing between bins. The zenith direction at UNIONS fields is 66–78% coherent over the survey, so more exposures do not average it, and a survey-wide mean-shear subtraction cannot remove a term whose sign changes with redshift. Euclid's illustrative budget is ⟨m⟩ = 1.5×10<sup>−3</sup> in total (Cropper et al. 2013, arXiv:1210.7691).</p>
<p><b>A colour term in g−i makes it worse.</b> Fitted to the stars and evaluated at each galaxy's g−i, it moves the mean size error from +0.04% to +0.19% and the zenith shape error from ~0 to +1.4×10<sup>−4</sup>. A star's g−i predicts its in-band spectrum; a galaxy's does not, because the break sits between g and i at a redshift the colour alone does not fix. A term in each galaxy's in-band mean wavelength (from photometric redshift and template) brings every type and redshift within ±0.25% in size, but not the shape: refraction's shape term depends on how the spectrum spreads across the band, not just its mean. Stage 1 found one colour term removed everything only because its stars and galaxies shared one family of power-law spectra.</p>
<p><b>Real stars against the twins.</b> Real stars shrink by {-SLOPE['real']:.2%} per magnitude of BP−RP, the stage-2 twins by {-SLOPE2['sim']:.2%} ({-SLOPE2['simoff']:.2%} without refraction). Per nanometre of in-band wavelength that is 0.125% (real, at fixed magnitude) against 0.068% (twins) and 0.062% for Kolmogorov seeing alone. If the real PSF depends on in-band wavelength at the real stars' rate, every size number here doubles. The leakage-by-colour sibling measured refraction's part among 9.3M real reserve stars at 1.11 ± 0.02 of the formula.</p>
<h3>Measured through metacal, with PSFEx (stage 2)</h3>
<p>The test of the whole chain from stars to shear. On six twins, PSFEx 3.21.1 with ShapePipe's configuration fits each CCD's noisy training stars. Galaxies with known shear are drawn through each point's <em>true</em> PSF at the galaxy's own spectrum. ShapePipe's metacal then measures them twice, once given the true PSF and once given PSFEx's model (4,560 galaxy points, exponentials of 0.30, 0.40 and 0.65″, near noiseless). The difference is the shear bias the PSF model causes.</p>
<figure>{img('figs/mcal_z.png', 'Shear bias from the PSF model through metacal, by galaxy redshift')}
<figcaption>Smallest galaxies (hlr 0.30″, T<sub>gal</sub>/T<sub>PSF</sub> = 1.09). Black: measured, PSFEx minus true PSF. Blue: predicted at each point from PSFEx's HSM size and shape error, m = δT<sub>P</sub>/T<sub>gal</sub> and c = −(T<sub>P</sub>/T<sub>gal</sub>)δg<sub>P</sub>. Amber: the chromatic error alone, from a quadratic fitted to noiseless stars. The blue lies a constant +1.3×10<sup>−3</sup> above the amber in m. Of that, 0.09% in T is the simulation's photon count (the stars were drawn with 1e6 photons, the truths with 4e6) and about 0.05% is PSFEx's own.</figcaption></figure>
<table><tr><th>galaxy hlr</th><th>T<sub>gal</sub>/T<sub>PSF</sub></th><th>m, true PSF</th><th>m, PSFEx</th><th>δm</th><th>predicted δT<sub>P</sub>/T<sub>gal</sub></th><th>slope per point</th></tr>
<tr><td>0.30″</td><td>1.09</td><td>+0.9×10<sup>−3</sup></td><td>+2.6×10<sup>−3</sup></td><td>+1.70×10<sup>−3</sup></td><td>+1.85×10<sup>−3</sup></td><td>0.94</td></tr>
<tr><td>0.40″</td><td>1.77</td><td>+1.7×10<sup>−3</sup></td><td>+2.7×10<sup>−3</sup></td><td>+1.02×10<sup>−3</sup></td><td>+1.14×10<sup>−3</sup></td><td>0.94</td></tr>
<tr><td>0.65″</td><td>4.04</td><td>+1.6×10<sup>−3</sup></td><td>+2.3×10<sup>−3</sup></td><td>+0.65×10<sup>−3</sup></td><td>+0.50×10<sup>−3</sup></td><td>0.91</td></tr></table>
<p>Three conclusions:</p>
<ul>
<li><b>The amplification law holds on realistic PSFs.</b> Slopes are 0.91–0.94 per point, and the means agree to 10–30%.</li>
<li><b>PSFEx itself contributes little.</b> Its size offset is about +0.05%, which is m ≈ +0.5×10<sup>−3</sup> at T<sub>gal</sub>/T<sub>PSF</sub> ≈ 1.</li>
<li><b>The redshift dependence is chromatic, and it is in the catalogue as UNIONS makes it.</b> m runs from −1.3×10<sup>−3</sup> to +6×10<sup>−3</sup> across redshift. c along the zenith reaches −1×10<sup>−3</sup> at z ≈ 0.65.</li>
</ul>
<p>With a perfect PSF, metacal's own m is +0.9×10<sup>−3</sup> to +1.7×10<sup>−3</sup> at this S/N, and c is below 10<sup>−6</sup>. One caution from the mis-weighted PSFEx runs: when a model's error sits in the profile's wings, the HSM size residual understates the bias. They gave 1.6–3.8× the m predicted from it.</p>
<details><summary>Stage 1's version, withdrawn</summary><p>With power-law spectra in a top-hat band and a colour map that made the stars 0.3–0.9 mag too red, the twins put the PSF at galaxy colours {abs(cT):.2%} too small and 5×10<sup>−4</sup> too round along the zenith, as a single constant, and one colour term in the spectral slope removed it.</p></details>
{piff_html}
<h2>What the size cut could become</h2>
<p>In ShapePipe's metacal, a PSF-model error is amplified by T<sub>PSF</sub>/T<sub>gal</sub>, checked on ShapePipe's own code to ~10%. That is 1.3× at today's cut (T/T<sub>PSF</sub> = 0.707 against the reconvolution PSF, T<sub>gal</sub>/T<sub>PSF</sub> ≈ 0.77 against the original) and 3× at the DES-style 0.3.
The sim's floors give the additive shear each galaxy size would suffer:</p>
<figure>{img('figs/sizecut.png', 'Additive shear vs galaxy size')}
<figcaption>RMS additive shear per component, √(ξ/2) × T<sub>PSF</sub>/T<sub>gal</sub>, from one epoch (stage 1). "As UNIONS" is the colour-term model plus stage 1's chromatic term, which stage 2 replaces with a redshift-dependent term of similar size within a bin. The shaded band is the Roman additive requirement (7–19×10<sup>−5</sup> per component across ℓ bands; Troxel et al. 2021, arXiv:1912.09481, Table A2).
Lines are the moment-space fits; PSFEx's pixel fit has half the 1–5′ variance, 0.7× these solid lines. At 1–5′ photon noise keeps every size above the band in one epoch. At 10–60′ a colour term halves today's error, and noiseless stars would bring galaxies down to T/T<sub>PSF</sub> ≈ 0.3 into it.</figcaption></figure>
<p>The mean size error has no noise bias worth the name. Without a colour term the quadratic was +0.27% too large on the first pass, which I first read as HSM noise bias on faint stars. But noiseless stars give the same +0.26%, so it was the colour term with its sign inverted. With a colour term, noisy and noiseless stars give {z['poly_col_per'][:, 2].mean():+.3%} and {z['poly_true_col_per'][:, 2].mean():+.3%}: brighter-fatter, about m ≈ +7×10<sup>−4</sup> at the cut. The chromatic term, by redshift, is the size bias that matters.</p>
<p><b>How the floor moves.</b> Star count: the thinning rows above. Exposures: photon noise, atmosphere and the fitted colour slope fall as 1/N<sub>exp</sub>; an unmodelled chromatic bias and the real static pattern do not.
Exposure time (argued, not simulated): star S/N² grows as t, so the photon-noise term falls as 1/t at fixed stars; the atmospheric field falls roughly as 1/t once t is well past the wind crossing time.
Galaxies as PSF stars (argued): in one exposure a galaxy's own shape is degenerate with the PSF's, so galaxies measure only the PSF <em>difference</em> between exposures. That is the per-exposure offset, at galaxy colours. It needs single-exposure galaxy measurements, which nibi does not have.</p>

<h2>Ground against space</h2>
<figure>{img('figs/cramer_rao.png', 'Shear information kept vs galaxy size')}
<figcaption>The Cramér–Rao shear information of a round exponential galaxy through each PSF, as a fraction of the same galaxy seen with no PSF, at equal depth. At hlr 0.5″, UNIONS keeps {R('unions_med', i05):.0%} against Euclid's {R('euclid_vis', i05):.0%}.
Finer pixels (dashed) change almost nothing. Below hlr ≈ 0.2″ almost nothing survives 0.58″ seeing, however well the PSF is known.</figcaption></figure>
<p>So a perfect PSF model does not make UNIONS a space survey. It removes the leakage that forces the size cut, but not the seeing's information loss, which is the hard floor under how far the cut can move.
The n<sub>eff</sub> comparison needs shape noise, depth and the real size–flux distribution, which is the Cail histogram requested above.</p>

<h2>Open questions</h2>
<ul>
<li><b>The missing half of the colour slope.</b> Measured spectra did not close it. Chromatic aberration in the corrector is the candidate, testable with the archive's r-band focus sequences and same-night multi-band exposures (CADC's file service was down on 9 Dec).</li>
<li><b>The static pattern.</b> Add the real repeatable focal-plane residual and the night-persistent instrument pattern to the optics. Rescale the atmosphere to the sibling's bound binned by seeing.</li>
<li><b>The sibling's GP on these twins.</b> On real held-out stars, <code>atmospheric-psf-coherence-and-model</code> finds PSFEx averaged with a von Kármán GP is 1.39× lower at 1–5′ (6σ). It finds the atmosphere is at most the fifth of the PSF that is new each exposure, and the rest a drifting instrument. Scoring that model against the twins' truth (~40 core-h) would say how close it gets to the instrument-exact floor. The sibling has put that choice to you.</li>
<li><b>n<sub>eff</sub> against Euclid and Roman</b> at their own depths, from Cail's histogram.</li>
</ul>

<h2>Where things are</h2>
<p>Code: <code>/project/6001537/cmurray/psf_ideal_sims/</code> (<code>sim.py</code>, <code>inputs.py</code>, <code>optfit.py</code>, <code>score.py</code>, <code>piff_fit.py</code>, <code>sizecut.py</code>, <code>cramer_rao.py</code>, <code>diag/</code>). Simulated summaries: <code>/scratch/cmurray/psfideal/v2/</code> (140 exposures, colours inverted), <code>v3c_dcr</code>, <code>v3c_nodcr</code>, <code>v3s</code> (6 each, stage-1 spectra), <code>v4_dcr</code>, <code>v4_nodcr</code> (6 each, measured spectra). Stage-2 code: <code>spectra.py</code>, <code>psfex_fit.py</code>, <code>gal_mcal.py</code>, <code>gal_mcal_read.py</code>, <code>fig_mcal_z.py</code>, <code>fig_chrom_z.py</code>, <code>diag/chrom_by_z.py</code>.
Findings under this fiber: <code>stage-2-no-fudges-plan</code>, <code>chromatic-psf-bias-at-galaxy-colours</code>, <code>image-level-psf-model-halves-small-scale-error</code>, <code>sim-matches-real-star-residuals</code>, <code>sim-atmosphere-against-measured-coherence</code>, <code>seeing-not-pixels-limits-shear-information</code>, <code>metacal-psf-error-amplification</code>, <code>size-cut-facts</code>.</p>
</main>
<div id="lb" hidden role="dialog" aria-modal="true"><button aria-label="Close">×</button><img alt=""><p></p></div>
<script>
(()=>{{const lb=document.getElementById('lb'),im=lb.querySelector('img'),cap=lb.querySelector('p');
const open=i=>{{im.src=i.currentSrc||i.src;im.alt=i.alt;
  cap.textContent=i.closest('figure')?.querySelector('figcaption')?.textContent||'';lb.hidden=false;lb.querySelector('button').focus()}};
document.querySelectorAll('figure img').forEach(i=>{{i.tabIndex=0;
  i.addEventListener('click',()=>open(i));i.addEventListener('keydown',e=>{{if(e.key==='Enter')open(i)}})}});
lb.addEventListener('click',()=>lb.hidden=true);
addEventListener('keydown',e=>{{if(e.key==='Escape')lb.hidden=true}})}})();
</script></body></html>"""
open(FIBER, 'w').write(html)
print('wrote', FIBER, len(html) // 1024, 'kB')

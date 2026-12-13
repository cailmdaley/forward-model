"""Write the image-patch constitution's tapestry.html, figures inlined, from data/TILE/qa/.

usage: python make_tapestry.py TILE OUT_HTML
"""
import base64
import json
import sys

tile, out = sys.argv[1:3]
Q = f"data/{tile}/qa"


def img(name, alt):
    b = base64.b64encode(open(f"{Q}/{name}", "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{alt}">'


s = {b: json.load(open(f"{Q}/{tile}_{b}_piff_vs_des.json")) for b in "griz"}
G = json.load(open(f"data/{tile}/gate/gate.json"))
N = json.load(open(f"data/{tile}/gate/null-s20261205.json"))
mt = json.load(open(f"data/{tile}/pizza-4000-4200-nomaskpiff/match_des.json"))


def pct(x):
    return f"{100 * x:+.2f}%"


# pipeline stages: (name, state, note). state: done / part / blocked / todo
STAGES = [
    ("Fetch", "done", "griz, 89–90% of DES's CCDs"),
    ("Prep", "done", "DES layout, zero points"),
    ("Piff", "done", "matches DES to <1%"),
    ("Cell coadds", "done", "DES's v15, whole tile"),
    ("Metadetect", "done", "DES's v10, griz"),
    ("DES cuts", "done", "v6 + joint mask"),
    ("Gate", "part", "at the noise null; r depth explained"),
    ("100 deg² patch", "todo", "response needs it"),
]
COL = {"done": "#00a888", "part": "#f2a600", "blocked": "#e24d8b", "todo": "#9c9c9c"}
W, H = 1000, 150
xs = [40 + i * (W - 80) / (len(STAGES) - 1) for i in range(len(STAGES))]
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="pipeline stages and their state">']
svg.append(f'<line x1="{xs[0]}" y1="50" x2="{xs[-1]}" y2="50" stroke="var(--rule)" stroke-width="3"/>')
for x, (n, st, note) in zip(xs, STAGES):
    fill = COL[st] if st != "todo" else "var(--bg)"
    svg.append(f'<circle cx="{x}" cy="50" r="15" fill="{fill}" stroke="{COL[st]}" stroke-width="3"/>')
    mark = {"done": "✓", "part": "◐", "blocked": "!", "todo": ""}[st]
    svg.append(f'<text x="{x}" y="55" text-anchor="middle" font-size="14" fill="#fff" font-weight="700">{mark}</text>')
    svg.append(f'<text x="{x}" y="92" text-anchor="middle" font-size="15" font-weight="600" fill="var(--ink)">{n}</text>')
    svg.append(f'<text x="{x}" y="112" text-anchor="middle" font-size="11.5" fill="var(--muted)">{note}</text>')
svg.append("</svg>")

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>DES Y6 cell coadds and metadetection on one tile</title>
<style>
:root{{--bg:#fbfaf7;--ink:#1d1d1b;--muted:#6b6b66;--rule:#d9d6cf;--plate:#f1eee7;--accent:#b0472b}}
@media (prefers-color-scheme:dark){{:root{{--bg:#191919;--ink:#efefef;--muted:#9c9c9c;--rule:#3a3a3a;--plate:#242424;--accent:#e88a6a}}}}
body{{background:var(--bg);color:var(--ink);font:16px/1.55 Georgia,"Iowan Old Style",serif;max-width:1040px;margin:0 auto;padding:28px 24px 60px}}
h1{{font-size:1.55rem;margin:0 0 4px}} h2{{font-size:1.2rem;margin:2.2em 0 .5em;border-bottom:1px solid var(--rule);padding-bottom:4px}}
.sub{{color:var(--muted);margin:0 0 18px}} .asof{{color:var(--muted);font-size:.85rem}}
.plate{{background:var(--plate);border-left:4px solid var(--accent);padding:14px 18px;margin:14px 0}}
.plate h3{{margin:0 0 6px;font-size:1.05rem}}
.nums{{display:flex;gap:28px;flex-wrap:wrap;margin:12px 0 4px}} .nums div{{min-width:150px}}
.nums b{{display:block;font-size:1.5rem;font-family:system-ui,sans-serif}} .nums span{{color:var(--muted);font-size:.85rem}}
figure{{margin:16px 0}} figure img{{max-width:100%;background:#fff;border-radius:4px}}
figcaption{{color:var(--muted);font-size:.9rem;margin-top:4px}}
table{{border-collapse:collapse;font-size:.92rem;margin:10px 0}} td,th{{padding:4px 12px;border-bottom:1px solid var(--rule);text-align:left}}
code{{font-size:.88em}} details{{margin:10px 0}} summary{{cursor:pointer;color:var(--accent)}}
</style></head><body>
<div id="lb" hidden role="dialog" aria-modal="true"><button aria-label="Close">×</button><img alt=""><p></p></div>
<style>
figure img{{cursor:zoom-in}}
#lb{{position:fixed;inset:0;z-index:50;background:rgba(10,12,16,.92);display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:10px;padding:max(16px,env(safe-area-inset-top,0px)) 16px 16px;cursor:zoom-out}}
#lb[hidden]{{display:none}}
#lb img{{max-width:100%;max-height:85vh;object-fit:contain;background:#fff;border-radius:4px}}
#lb p{{color:#dde3ec;max-width:90ch;font-size:.9rem;margin:0}}
#lb button{{position:absolute;top:max(10px,env(safe-area-inset-top,0px));right:14px;font-size:28px;
  background:none;border:0;color:#fff;cursor:pointer}}
</style>

<p class="asof">As of 5 December 2026 · pilot tile {tile} (RA 36.5, Dec −4.3, in XMM-LSS)</p>
<h1>DES Y6 cell coadds and metadetection, rebuilt from public images</h1>
<p class="sub">Rung C of the DES Y6 redo: from single-epoch exposures to a metadetection catalogue on one tile, to be matched against DES's public catalogue object by object.</p>
{''.join(svg)}

<div class="plate">
<h3>Nothing needs you. Two decisions taken, either of which you may overrule</h3>
<p><b>The gate is scored against our own noise null, not a fixed 98%.</b> After DES's cuts, our pipeline run twice on the same pixels with two noise seeds matches itself only 84% both ways, because faint objects cross the S/N 10 and size cuts with every noise draw. No rerun of metadetection, DES's own included, could reach 98%. The alternative was to keep 98% and call the pilot failed.</p>
<p><b>The 0.5% response test moves to the 100 deg² patch.</b> On one tile the response ratio carries ±0.06 (jackknife), so 0.5% needs about 170 tiles.</p>
</div>

<h2>Where it stands</h2>
<p>One full DES tile, DES0226-0416, has been rebuilt from public images with DES's own configurations: Piff, pizza-cutter cell coadds (v15), metadetection (v10, griz) and DES's v6 source cuts with the public joint mask. <b>Against DES's public catalogue, our objects match as well as two of our own noise realisations match each other, less 1–3 points, and the mean shapes agree.</b> We come out about 2% shallower than DES: S/N is 2% lower and counts 2% short. <b>The r part of that is explained by inputs:</b> where we coadd the same r epochs as DES our r S/N is 0.996 of DES's, and the r epochs we lack are mostly one exposure (597602) that the public archive does not hold. The i and z part is most likely the reduction: on the one CCD where DES's own pixels are public, CP's pixels are 1.3% noisier than DES's for the same photons. These numbers are run 2, which restored a g exposure that run 1 had lost to a wrong md5 in the archive; every gate number moved by less than its error.</p>
<div class="nums">
<div><b>{100*G['frac_des_matched']:.1f}% · {100*G['frac_ours_matched']:.1f}%</b><span>matched after cuts, DES→ours · ours→DES (null {100*N['frac_des_matched']:.1f}% · {100*N['frac_ours_matched']:.1f}%)</span></div>
<div><b>{G['count_ratio']:.3f}</b><span>counts, ours / DES (null {N['count_ratio']:.3f})</span></div>
<div><b>{G['s2n_ratio_median']:.3f}</b><span>median S/N, ours / DES (null {N['s2n_ratio_median']:.3f})</span></div>
<div><b>{G['dg1_mean']:+.4f}, {G['dg2_mean']:+.4f}</b><span>mean Δg₁, Δg₂ (±{G['dg_mean_err']:.4f})</span></div>
<div><b>{G['R_ratio']:.2f} ± {G['jackknife_err']['R_ratio']:.2f}</b><span>response, ours / DES, one tile</span></div>
<div><b>~47</b><span>core-hours and 7.6 GB of MEDS per griz tile</span></div>
</div>

<h2>The tile gate</h2>
<p>We ran the whole tile twice, with two coadd seeds, and scored both against DES's public no-tomography catalogue (every object passing DES's cuts, binned or not), using DES's v6 raw cuts and the public Y6 joint mask. The second seed draws new noise images for metadetection's correction, so it measures what a different noise realisation alone does to every gate number.</p>
<figure>{img('gate.png', 'tile gate against DES and against our own second seed')}
<figcaption>Left: match fractions after cuts and the count ratio, ours against DES (black) and ours against our own second seed (green); the dotted line is the original 98% gate. Right: per-object S/N ratio on matched pairs. Against DES there is a low-S/N tail, from slices where we have fewer epochs, which our second seed does not show.</figcaption></figure>
<table><tr><th></th><th>ours vs DES</th><th>ours vs ours, second seed</th></tr>
<tr><td>objects after cuts</td><td>{G['n_ours']:,} vs {G['n_des']:,}</td><td>{N['n_ours']:,} vs {N['n_des']:,}</td></tr>
<tr><td>matched, reference → ours / ours → reference</td><td>{100*G['frac_des_matched']:.1f}% / {100*G['frac_ours_matched']:.1f}%</td><td>{100*N['frac_des_matched']:.1f}% / {100*N['frac_ours_matched']:.1f}%</td></tr>
<tr><td>mean Δg₁, Δg₂ on pairs</td><td>{G['dg1_mean']:+.4f}, {G['dg2_mean']:+.4f}</td><td>{N['dg1_mean']:+.4f}, {N['dg2_mean']:+.4f}</td></tr>
<tr><td>R11, R22 (ours; reference)</td><td>{G['R11_ours']:.3f}, {G['R22_ours']:.3f}; {G['R11_des']:.3f}, {G['R22_des']:.3f}</td><td>{N['R11_ours']:.3f}, {N['R22_ours']:.3f}; {N['R11_des']:.3f}, {N['R22_des']:.3f}</td></tr>
<tr><td>R ratio (jackknife over 20 slice blocks)</td><td>{G['R_ratio']:.3f} ± {G['jackknife_err']['R_ratio']:.3f}</td><td>{N['R_ratio']:.3f} ± {N['jackknife_err']['R_ratio']:.3f}</td></tr>
<tr><td>median S/N ratio on pairs</td><td>{G['s2n_ratio_median']:.3f}</td><td>{N['s2n_ratio_median']:.3f}</td></tr></table>
<p><b>What the misses are.</b> Of {G['des_unmatched_first_failed_cut']['n_unmatched']:,} DES objects without a match, {G['des_unmatched_first_failed_cut']['T_ratio<0.5']:,} have a counterpart in our catalogue that fails T/T_PSF ≥ 0.5 and {G['des_unmatched_first_failed_cut']['s2n<10']:,} one failing S/N > 10. Only {G['des_unmatched_first_failed_cut']['no_detection_within_radius']} have no detection at all. Our second seed gives the same pattern ({N['des_unmatched_first_failed_cut']['T_ratio<0.5']:,}, {N['des_unmatched_first_failed_cut']['s2n<10']:,}, {N['des_unmatched_first_failed_cut']['no_detection_within_radius']}), with fewer S/N failures. That excess is the 2% depth deficit.</p>
<p><b>Where the depth goes.</b> Our epochs per slice differ from DES's in every band, and the S/N follows them. DES's cuts were made on dereddened fluxes (its dereddened i reaches 24.698 against the 24.7 limit, its raw i 24.729). We deredden ours with E(B−V) recovered from DES's own flux ratios, since the SFD map is served only from BNL. Cutting on raw fluxes instead changes the counts by 0.1%.</p>
<figure>{img('depth.png', 'S/N ratio against the per-band epoch difference')}
<figcaption>Left: median pgauss S/N, ours over DES, on matched pairs grouped by how many more or fewer epochs our slice has in that band; dotted lines are √(n_ours/n_DES). Right: the share of pairs whose slice has fewer or more epochs than DES's. The fit in the legend runs over all pairs; the grouped medians are selected by which epochs a slice holds, so read them as a picture.</figcaption></figure>
<ul>
<li><b>r is settled.</b> 38% of pairs sit in slices with fewer r epochs than DES's, and each lost epoch costs the √n it should. At equal epochs our r S/N is 0.996 ± 0.002 of DES's. Of DES's 150 r CCD epochs on the tile we hold 139, and all 11 we lack are exposure 597602, which is not in the NOIRLab archive. Our r flux is a flat 1.6% low, the same at every S/N, size and place on the tile: a zero-point offset, which scales signal and noise alike and leaves S/N alone.</li>
<li><b>i and z: most likely CP's noisier pixels.</b> There we hold more epochs than DES, and they buy less than √n (z slope 0.74): the extras are the shallow epochs DES dropped (0.2–0.3 of an average epoch's weight), and our i and z S/N stays 1–2% below DES's. On DES's one public CCD (z), CP's sky noise is 1.3% above DES Final Cut's for the same photons, and the two weight maps are equally honest about their own pixels (ratio 0.999), so that is a real per-epoch S/N loss, not a convention. Across the tile CP's weights are equally honest in g, r, i and z (to 0.4%). About 0.3% of the 1.3% is fpack quantisation (CP compresses at q=4, DES at q=16), which every band shares and which matches r's 0.996; a pattern shared between exposures of one CCD, consistent with CP's i/z fringe-template subtraction, is ~0.3% more; the remaining ~0.7% is unattributed. Only one z CCD of DES pixels is public, so this cannot be checked in i.</li>
<li><b>g, through the PSF.</b> 73 slices are empty (DES has 8 objects in them), because metadetect needs all four bands. 8 of them, newly empty in run 2, lost their only usable g epoch: the g Piff model of 697637 CCD 46 (32 stars) now evaluates to NaN somewhere on DES's Piff-failure grid, so pizza-cutter drops the whole CCD. In run 1 the same CCD passed and 596808 CCD 49 failed. Adding 702779's stars to the band's PSF-star union changed which marginal g fits fail.</li>
</ul>
<p><b>How it was scored.</b> <code>match_gate.py</code> and <code>gate.sbatch</code>. The v6 cuts' own mdet mask and the SFD dust map are served only from BNL, which was unreachable all day; the public joint mask stands in for the first and DES's own flux ratios for the second. A fresh agent (Opus) recomputed the counts, match fractions, mean shapes, responses and S/N ratio from the catalogues with its own script and got the same numbers; it also caught that DES cut on dereddened fluxes, which I had first read the other way.</p>

<h2>Our Piff models match DES's</h2>
<p>DES's Y6 Piff models are not public, so we refit them with DES's settings (read from the one public Y6 model: PixelGrid 17×17 at 0.30″, cubic in position and linear in colour). The public PSF-star file gives, at every DES star, DES's model size and shape there, which makes a direct check possible on every CCD: draw our model at the same stars and compare.</p>
<figure>{img('piff_vs_des.png', 'our Piff against DES model per CCD')}
<figcaption>Median size differences are {pct(s['r']['dT_median'])} (r), {pct(s['i']['dT_median'])} (i) and {pct(s['z']['dT_median'])} (z); 90% of CCDs lie within ±1%. Mean shape differences are below 4×10⁻⁴ in every band. The z offset is the largest; z is keyed on i−z as the v15 config evaluates it, while DES's one public test model is keyed on g−i.</figcaption></figure>

<h2>DES's public PSF-star file is truncated, and how we work around it</h2>
<p>In <code>piff_y6a2_v3_public_final.h5</code> the train table has exactly as many rows as the reserve table (109,789,926), though DES reserved 20%. Only 26% of CCD epochs keep any train stars; the rest have about 15 reserve stars, under the coadd config's minimum of 30, so 85 of 116 r-band fits failed. Since a star DES chose on one exposure is a PSF star on the others, each CCD now takes every DES PSF star of its band that falls on it from any exposure. This contains 99–100% of each CCD's own public stars.</p>
<figure>{img('star_lists.png', 'stars per CCD before and after')}
<figcaption>Orange CCD epochs had only DES's reserve stars; the union lifts them to 30–95 fitted stars. Three CCD epochs stay below 30 and are dropped by the v15 cut, as DES's rule would.</figcaption></figure>

<h2>Cell coadds run on our inputs</h2>
<p>pizza-cutter runs unmodified with the Y6 v15 configuration, apart from the WCS: DES used the pixmappy solutions stored in their Piff files, which are not public, so we use the CP header TPV (<code>wcs_type: image</code>). A short wrapper (<code>run_pizza_cutter.py</code>) lets a Piff model carry that WCS; pizza-cutter's own draw path already supports it. The cluster has no <code>fpack</code>, so <code>bin/fpack</code> compresses with the same RICE quantization through fitsio.</p>
<figure>{img('cell_coadd.png', 'one r-band cell coadd and its PSF')}
<figcaption>A 200×200-pixel r slice with 6 epochs: sky subtracted to zero, sources and noise as expected, 1.5–3% of pixels masked, and a unit-sum PSF. Cells here have 3–6 r epochs; how that compares with DES's own depth is not yet checked.</figcaption></figure>

<h2>Before the cuts: our metadetection finds DES's objects (200-slice test)</h2>
<p>On slices 4000–4199 of the tile we ran metadetection with the Y6 v10 configuration and matched DES's public noshear objects to ours within 1″, using our copy of each object from its own slice (each object is also detected in the slices that overlap it; pizza-cutter-metadetect flags those copies, and DES's catalogue keeps only the home copy). DES's catalogue already has its cuts applied, so this direction, DES → ours, is the one that is meaningful before our cuts are.</p>
<table><tr><th>quantity, ours / DES (median)</th><th>value</th></tr>
<tr><td>DES objects found within 1″</td><td>{mt['n_des']} of {mt['n_des']}, median separation {mt['sep_median_arcsec']:.2f}″</td></tr>
<tr><td>signal-to-noise (gauss)</td><td>{mt['s2n_ratio_median']:.3f}</td></tr>
<tr><td>size T (pgauss)</td><td>{mt['T_ratio_median']:.3f}</td></tr>
<tr><td>flux r / i / z (DES's, not dereddened)</td><td>{mt['flux_ratio_median']['r']:.3f} / {mt['flux_ratio_median']['i']:.3f} / {mt['flux_ratio_median']['z']:.3f}</td></tr>
<tr><td>mean Δg₁, Δg₂</td><td>{mt['dg1_mean']:+.3f}, {mt['dg2_mean']:+.3f} (each ±0.008)</td></tr>
<tr><td>scatter of Δg</td><td>{mt['dg_std']:.3f}, against DES's shape spread {mt['g_std_des']:.3f}</td></tr></table>
<figure>{img('match_des.png', 'our shapes against DES, and the scatter against our own run-to-run null')}
<figcaption>Left: our gauss shapes against DES's for the 296 matched objects. Middle: the scatter of the shape difference in bins of DES S/N, ours − DES (black) against ours − ours with a second coadd seed (green), which draws new noise images for metadetect's correction. Right: our S/N, size and i flux over DES's.</figcaption></figure>
<p>The mean shape differences are consistent with zero, and our shape spread equals DES's to 2%. The scatter of the differences was 1.9 times what the reported errors give, so the fair null is our own run-to-run scatter. Rerunning metadetect alone with a new seed changes almost nothing (Δg std 0.007), because the noise metadetect adds comes from the noise images pizza-cutter draws with the coadd seed. Rerunning the coadds with a second seed gives the real null: ours − DES over ours − ours is <b>1.05</b> above S/N 40, <b>1.04</b> at 20–40 and <b>1.17</b> at 10–20, each ±0.06. So DES's shapes differ from ours by about what a different noise realisation gives. The faint-end excess, about 2.5σ, is where the extra z epoch and the different CP masks would show.</p>
<p>These 200 slices were run in r, i, z with the Piff-failure mask off, before <code>des_y6utils</code> was installed. The tile gate above uses DES's full configuration.</p>

<h2>Open questions</h2>
<ul>
<li><b>The extra i and z epochs.</b> They are not whole CCDs DES skipped, not v15's FWHM cut and not the Piff-failure mask. That leaves pizza-cutter's per-slice rejections, where our CP-derived mask bits differ from DESDM's. Dumping its rejection reasons on one disputed slice would name the cut.</li>
<li><b>Marginal Piff fits.</b> About 9 of 155 g CCD models (and 8 r, 4 i, 2 z) fail DES's Piff-failure test, and which ones fail moves with the star list. Each failure empties or thins the slices it covers. It is a small loss of area, not a bias, but a patch run should report it per tile.</li>
<li><b>Response.</b> One tile gives ±6%, so 0.5% needs the 100 deg² patch, about 190 tiles at ~47 core-hours each (~9,000 core-hours) and 1 TB of inputs streamed through. That is the orchestrator's call.</li>
<li><b>Does the reduction difference matter?</b> CP images stand in for DES's Final Cut and equal it to 0.1% in pixels on the one public DES CCD. In r the depth deficit is wholly inputs; in i and z it is most likely the reduction (CP's pixels 1.3% noisier on that CCD), which no code change on our side can remove.</li>
</ul>

<details><summary>Pointers</summary>
<p>Code: <code>/project/6001537/cmurray/des_y6_redo/image_patch</code> (repo <code>calumhrmurray/des_y6_redo</code>). Per tile: <code>fetch_tile.sbatch TILE g,r,i,z</code> → <code>prep.sbatch</code> → <code>piff.sbatch</code> → <code>post_piff.sbatch</code> → <code>sbatch --array=0-9 pizza.sbatch TILE</code> → <code>gate.sbatch TILE [--null SEED]</code>. QA: <code>piff_vs_des.py</code>, <code>qa_figures.py</code>. Match: <code>match_des.py</code>, <code>mdet.sbatch</code>. Findings: <code>image-patch-coadds-and-metadetect/public-piff-train-table-truncated</code>, <code>…/extra-epochs-in-our-slices</code>, <code>…/post-cut-match-is-noise-limited</code>, <code>…/cp-pixels-match-des-final-cut</code>, <code>…/r-depth-gap-is-missing-epochs</code>.</p>
</details>

<script>
(()=>{{const lb=document.getElementById('lb'),im=lb.querySelector('img'),cap=lb.querySelector('p');
const open=i=>{{im.src=i.currentSrc||i.src;im.alt=i.alt;
  cap.textContent=i.closest('figure')?.querySelector('figcaption')?.textContent||'';lb.hidden=false;lb.querySelector('button').focus()}};
document.querySelectorAll('figure img').forEach(i=>{{i.tabIndex=0;
  i.addEventListener('click',()=>open(i));i.addEventListener('keydown',e=>{{if(e.key==='Enter')open(i)}})}});
lb.addEventListener('click',()=>lb.hidden=true);
addEventListener('keydown',e=>{{if(e.key==='Escape')lb.hidden=true}})}})();
</script>
</body></html>
"""
open(out, "w").write(html)
print("wrote", out, len(html) // 1024, "kB")

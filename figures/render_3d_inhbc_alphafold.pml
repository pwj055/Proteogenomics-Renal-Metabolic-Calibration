# Reproducible matte-shaded AlphaFold DB v6 3D render script (PyMOL)
# Real coordinates from local alphafold_v16/: CST3 (P01034, compact), HAVCR1 (Q96D42, glycosylated ectodomain), INHBC (P55103, p.R322Q)
bg_color white
set ray_opaque_background, 0
set antialias, 2
set ray_trace_mode, 1
set ray_shadow, 0
set ambient, 0.45
set direct, 0.55
set specular, 0.15
set shininess, 15
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1
set depth_cue, 0

# Example: Mature INHBC (residues 237-352) highlighting missense p.R322Q (residue 322)
load ../../01_raw_data_intake/PlanB_KIReports/alphafold_v16/AF-P55103-F1.pdb.gz, inhbc_full
create inhbc_mature, inhbc_full and resi 237-352
hide everything
show cartoon, inhbc_mature
color 0x2A7B6F, inhbc_mature
show sticks, inhbc_mature and resi 322
color 0xB83A2D, inhbc_mature and resi 322
orient inhbc_mature
zoom inhbc_mature, 4
ray 2400, 1800
png panels_vector/Render3D_INHBC_mature_R322.png, dpi=600

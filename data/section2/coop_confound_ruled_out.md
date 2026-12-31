# COOP_GROUP_* confound: ruled out by existing B200 patch runs (no new spend)

Confound: in the isolation matrix, COOP_GROUP_INSTR_OFFSETS (attr 0x28) / COOP_GROUP_MASK_REGIDS (0x29)
have 1 entry in every occ=32 kernel and 3-5 in every occ=1 kernel.

Test: same cubin image, flip only the VRC byte (attr 0x4a), coop records untouched.
Cubins verified byte-identical to the arrays embedded in build/patched_cubins.h (what ran on B200).
P0_orig_plain and P0_orig_dormant are the same image (sha256 bcf5ccc858ff…), launching different kernels.

| id                 | kernel    | bytes changed vs P0          | coop sites (merc) | VRC (merc) | occ_api | span_us  |
|--------------------|-----------|------------------------------|-------------------|------------|--------:|---------:|
| P0_orig_plain      | k_plain   | —                            | 1                 | 0x00       | 32      | 1000.3   |
| P1b_plain_merc0x80 | k_plain   | 1  (0x38fa: 00->80)          | 1 (identical)     | 0x80       | 1       | 10005.0  |
| P0_orig_dormant    | k_dormant | —                            | 5                 | 0x80       | 1       | 10009.2  |
| P2_dormant_0x00    | k_dormant | 2  (0x0f0e, 0x385a: 80->00)  | 5 (identical)     | 0x00       | 32      | 1000.3   |

Dose-response with coop count fixed at 1 (k_plain, both copies patched):
VRC 0x01->32, 0x10->8, 0x20->4, 0x40->2, 0x41->1, 0x80->1  (= min(32, floor(128/VRC)))

## Single-byte reverse intervention (already run on a B200: `followup_lab caps` stage, 2026-12-13)
Data: data/followup_20261213/followup_caps.csv. Cubins verified == build/followup_cubins.h arrays.
F_dormant_orig is byte-identical to P0_orig_dormant. 10 CTAs/SM, 1 ms hold, 2 reps.

| id                 | bytes changed vs orig                         | coop sites | occ_api | max_live | span_us |
|--------------------|-----------------------------------------------|-----------:|--------:|---------:|--------:|
| F_dormant_orig     | —                                             | 5          | 1       | 1        | 10008.8 |
| F_dormant_merc0x00 | 1 (0x385a, .nv.merc.nv.info.k_dormant, 80->00)| 5          | 32      | 10       | 1000.5  |
| F_dormant_info0x00 | 1 (0x0f0e, .nv.info.k_dormant, 80->00)        | 5          | 1       | 1        | 10009.1 |
| F_plain_merc0x80   | 1 (0x38fa, .nv.merc.nv.info.k_plain, 00->80)  | 1          | 1       | 1        | 10005.2 |

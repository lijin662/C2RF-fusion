"""Paper module registry for RASC-Fuse.

RDFE: Reliability-aware Detail and Frequency Experts (moe_freq).
CIG: Complementary Interaction Gate (complementary).
RFL: Reliability-guided Fusion Loss (reliability).
DLC: Domain-aware Luminance Calibration (OS postprocess).
DDC: Detail and source calibration (RoadScene postprocess).
"""
MODULES = {
    'RDFE': {'fusion_type': 'moe_freq'},
    'CIG': {'interaction_type': 'complementary'},
    'RFL': {'loss_type': 'reliability'},
    'DLC': {'postprocess': 'domain_calibration'},
    'DDC': {'postprocess': 'detail_calibration+source_consistency'},
    'RMSC': {'input': 'modality_calibration'},
}

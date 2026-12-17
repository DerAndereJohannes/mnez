"""Montages of the Brain Products caps, by the code printed on the cap::

    raw.set_montage(mnez.caps.read_bvef(mnez.caps.Cap.CAC_64))

A cap made for more than one amplifier ends in ``_REF`` (BrainAmp, LiveAmp) or ``_NO_REF``
(actiCHamp). The first time you use a cap, its file is downloaded from
https://www.brainproducts.com/downloads/cap-montages/ and kept in a local cache; the files are
not part of mnez.
"""

import enum
from pathlib import Path

import mne
import pooch
from defusedxml import ElementTree

URL = "https://www.brainproducts.com/download/{}/"

FILES = {
    "AS-128_NO_REF": ("acticap_slim_for_actichamp_as-zip", "AS-128/AS-128_NO_REF.bvef"),
    "AS-128_REF": ("acticap_slim_for_actichamp_as-zip", "AS-128/AS-128_REF.bvef"),
    "AS-160_NO_REF": ("acticap_slim_for_actichamp_as-zip", "AS-160/AS-160_NO_REF.bvef"),
    "AS-160_REF": ("acticap_slim_for_actichamp_as-zip", "AS-160/AS-160_REF.bvef"),
    "AS-32_REF": ("acticap_slim_for_actichamp_as-zip", "AS-32/AS-32_REF.bvef"),
    "AS-64_NO_REF": ("acticap_slim_for_actichamp_as-zip", "AS-64/AS-64_NO_REF.bvef"),
    "AS-64_REF": ("acticap_slim_for_actichamp_as-zip", "AS-64/AS-64_REF.bvef"),
    "AS-96_NO_REF": ("acticap_slim_for_actichamp_as-zip", "AS-96/AS-96_NO_REF.bvef"),
    "AS-96_REF": ("acticap_slim_for_actichamp_as-zip", "AS-96/AS-96_REF.bvef"),
    "ASG-128_NO_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-128/AS-128_NO_REF.bvef",
    ),
    "ASG-128_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-128/AS-128_REF.bvef",
    ),
    "ASG-160_NO_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-160/AS-160_NO_REF.bvef",
    ),
    "ASG-160_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-160/AS-160_REF.bvef",
    ),
    "ASG-32_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-32/AS-32_REF.bvef",
    ),
    "ASG-64_NO_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-64/AS-64_NO_REF.bvef",
    ),
    "ASG-64_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-64/AS-64_REF.bvef",
    ),
    "ASG-96_NO_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-96/AS-96_NO_REF.bvef",
    ),
    "ASG-96_REF": (
        "acticap_slim_for_actichamp_as-zip-2",
        "actiCAP_slim_for_actiCHamp_ASG/actiCAP_slim_for_actiCHamp_ASG/ASG-96/AS-96_REF.bvef",
    ),
    "ASP-128_NO_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for actiChamp_Plus_ASP/CACS-128/CACS-128_NO_REF.bvef",
    ),
    "ASP-128_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for BrainAmpDC_ASP/CACS-128/CACS-128_REF.bvef",
    ),
    "ASP-160_NO_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for actiChamp_Plus_ASP/CACS-160/CACS-160_NO_REF.bvef",
    ),
    "ASP-32_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for BrainAmpDC_ASP/CACS-32/CACS-32_REF.bvef",
    ),
    "ASP-64_NO_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for actiChamp_Plus_ASP/CACS-64/CACS-64_NO_REF.bvef",
    ),
    "ASP-64_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for BrainAmpDC_ASP/CACS-64/CACS-64_REF.bvef",
    ),
    "ASP-96_NO_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for actiChamp_Plus_ASP/CACS-96/CACS-96_NO_REF.bvef",
    ),
    "ASP-96_REF": (
        "acticap_slim_asp-zip",
        "actiCap_slim_for BrainAmpDC_ASP/CACS-96/CACS-96_REF.bvef",
    ),
    "ASPG-128_NO_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for actiChamp_Plus_ASPG/CACS-128/CACS-128_NO_REF.bvef",
    ),
    "ASPG-128_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for BrainAmpDC_ASPG/CACS-128/CACS-128_REF.bvef",
    ),
    "ASPG-160_NO_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for actiChamp_Plus_ASPG/CACS-160/CACS-160_NO_REF.bvef",
    ),
    "ASPG-32_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for BrainAmpDC_ASPG/CACS-32/CACS-32_REF.bvef",
    ),
    "ASPG-64_NO_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for actiChamp_Plus_ASPG/CACS-64/CACS-64_NO_REF.bvef",
    ),
    "ASPG-64_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for BrainAmpDC_ASPG/CACS-64/CACS-64_REF.bvef",
    ),
    "ASPG-96_NO_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for actiChamp_Plus_ASPG/CACS-96/CACS-96_NO_REF.bvef",
    ),
    "ASPG-96_REF": (
        "acticap_slim_aspg",
        "actiCap_slim_for BrainAmpDC_ASPG/CACS-96/CACS-96_REF.bvef",
    ),
    "BC-128": ("braincap_bc-zip", "BrainCap/BrainCap 128 Channel/BC-128.bvef"),
    "BC-22": ("braincap_bc-zip", "BrainCap/BrainCap 22 Channel/BC-22.bvef"),
    "BC-256": ("braincap_bc-zip", "BrainCap/BrainCap 256 Channel/BC-256.bvef"),
    "BC-32": ("braincap_bc-zip", "BrainCap/BrainCap 32 Channel/BC-32.bvef"),
    "BC-64": ("braincap_bc-zip", "BrainCap/BrainCap 64 Channel/BC-64.bvef"),
    "BC-96": ("braincap_bc-zip", "BrainCap/BrainCap 96 Channel/BC-96.bvef"),
    "BC-MEG-128": ("braincap_meg-zip", "BrainCap_MEG/BrainCap MEG 128/BC-MEG-128.bvef"),
    "BC-MEG-32": ("braincap_meg-zip", "BrainCap_MEG/BrainCap MEG 32/BC-MEG-32.bvef"),
    "BC-MEG-64": ("braincap_meg-zip", "BrainCap_MEG/BrainCap MEG 64/BC-MEG-64.bvef"),
    "BC-MR-128": ("braincap_mr-zip", "BrainCap MR 128 Channel/BC-MR-128.bvef"),
    "BC-MR-32": ("braincap_mr-zip", "BrainCap MR 32 Channel/BC-MR-32.bvef"),
    "BC-MR-64": ("braincap_mr-zip", "BrainCap MR 64 Channel/BC-MR-64.bvef"),
    "BC-MR-96": ("braincap_mr-zip", "BrainCap MR 96 Channel/BC-MR-96.bvef"),
    "BC-MR3-128": ("braincap_mr3-zip", "BrainCap MR3 128 Channel/BC-MR3-128.bvef"),
    "BC-MR3-32": ("braincap_mr3-zip", "BrainCap MR3 32 Channel/BC-MR3-32.bvef"),
    "BC-MR3-64": ("braincap_mr3-zip", "BrainCap MR3 64 Channel/BC-MR3-64.bvef"),
    "BC-MR3-96": ("braincap_mr3-zip", "BrainCap MR3 96 Channel/BC-MR3-96.bvef"),
    "BC-MRS-15": ("braincap_mr_sleep-zip", "BrainCap MR Sleep 15 AASM/BC-MRS-15.bvef"),
    "BC-MRS-32": ("braincap_mr_sleep-zip", "BrainCap MR Sleep 32/BC-MRS-32.bvef"),
    "BC-MRS-64": ("braincap_mr_sleep-zip", "BrainCap MR sleep 64/BC-MRS-64.bvef"),
    "BC-MRS3-15": (
        "braincap_mr3_sleep-zip",
        "BrainCap MR3 Sleep 15 AASM/BC-MRS3-15.bvef",
    ),
    "BC-MRS3-32": ("braincap_mr3_sleep-zip", "BrainCap MR3 Sleep 32/BC-MRS3-32.bvef"),
    "BC-MRS3-64": ("braincap_mr3_sleep-zip", "BrainCap MR3 sleep 64/BC-MRS3-64.bvef"),
    "BC-SL-128": (
        "braincap_sleep_bca-sl_bc-sl-zip",
        "BrainCap Sleep_BCA-SL_BC-SL/BrainCap Sleep for BrainAmp/BC-SL-128.bvef",
    ),
    "BC-SL-32": (
        "braincap_sleep_bca-sl_bc-sl-zip",
        "BrainCap Sleep_BCA-SL_BC-SL/BrainCap Sleep for BrainAmp/BC-SL-32.bvef",
    ),
    "BC-SL-64": (
        "braincap_sleep_bca-sl_bc-sl-zip",
        "BrainCap Sleep_BCA-SL_BC-SL/BrainCap Sleep for BrainAmp/BC-SL-64.bvef",
    ),
    "BC-TMS-128": ("braincap_tms-zip", "BrainCap_TMS/BrainCap TMS 128/BC-TMS-128.bvef"),
    "BC-TMS-32": ("braincap_tms-zip", "BrainCap_TMS/BrainCap TMS 32/BC-TMS-32.bvef"),
    "BC-TMS-64": ("braincap_tms-zip", "BrainCap_TMS/BrainCap TMS 64/BC-TMS-64.bvef"),
    "BC-TMS-96": ("braincap_tms-zip", "BrainCap_TMS/BrainCap TMS 96/BC-TMS-96.bvef"),
    "BCA-SL-128": (
        "braincap_sleep_bca-sl_bc-sl-zip",
        "BrainCap Sleep_BCA-SL_BC-SL/BrainCap Sleep for actiCHamp/BCA-SL-128.bvef",
    ),
    "BCA-SL-32": (
        "braincap_sleep_bca-sl_bc-sl-zip",
        "BrainCap Sleep_BCA-SL_BC-SL/BrainCap Sleep for actiCHamp/BCA-SL-32.bvef",
    ),
    "BCA-SL-64": (
        "braincap_sleep_bca-sl_bc-sl-zip",
        "BrainCap Sleep_BCA-SL_BC-SL/BrainCap Sleep for actiCHamp/BCA-SL-64.bvef",
    ),
    "CAC-128": ("acticap_cac-zip", "actiCAP 128/AC-128.bvef"),
    "CAC-21": ("acticap_cac-zip", "actiCAP 21/AC-21.bvef"),
    "CAC-32": ("acticap_cac-zip", "actiCAP 32/AC-32.bvef"),
    "CAC-64": ("acticap_cac-zip", "actiCAP 64/AC-64.bvef"),
    "CAC-96": ("acticap_cac-zip", "actiCAP 96/AC-96.bvef"),
    "CACS-128_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-128/CACS-128_NO_REF.bvef",
    ),
    "CACS-128_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-128/CACS-128_REF.bvef",
    ),
    "CACS-160_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-160/CACS-160_NO_REF.bvef",
    ),
    "CACS-160_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-160/CACS-160_REF.bvef",
    ),
    "CACS-21_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS_21/CACS-21_REF.bvef",
    ),
    "CACS-32_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-32/CACS-32_REF.bvef",
    ),
    "CACS-64_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-64/CACS-64_NO_REF.bvef",
    ),
    "CACS-64_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-64/CACS-64_REF.bvef",
    ),
    "CACS-96_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-96/CACS-96_NO_REF.bvef",
    ),
    "CACS-96_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-96/CACS-96_REF.bvef",
    ),
    "CAP-128": (
        "acticap_electrode_cap_cap-zip",
        "actiCHamp electrode cap 128/AP-128.bvef",
    ),
    "CAP-160": (
        "acticap_electrode_cap_cap-zip",
        "actiCHamp electrode cap 160/AP-160.bvef",
    ),
    "CAP-64": (
        "acticap_electrode_cap_cap-zip",
        "actiCHamp electrode cap 64/AP-64.bvef",
    ),
    "CAP-96": (
        "acticap_electrode_cap_cap-zip",
        "actiCHamp electrode cap 96/AP-96.bvef",
    ),
    "CAS-128_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-128/CACS-128_NO_REF.bvef",
    ),
    "CAS-128_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-128/CACS-128_REF.bvef",
    ),
    "CAS-160_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-160/CACS-160_NO_REF.bvef",
    ),
    "CAS-160_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-160/CACS-160_REF.bvef",
    ),
    "CAS-21_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS_21/CACS-21_REF.bvef",
    ),
    "CAS-32_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-32/CACS-32_REF.bvef",
    ),
    "CAS-64_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-64/CACS-64_NO_REF.bvef",
    ),
    "CAS-64_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-64/CACS-64_REF.bvef",
    ),
    "CAS-96_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-96/CACS-96_NO_REF.bvef",
    ),
    "CAS-96_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-96/CACS-96_REF.bvef",
    ),
    "CLA-32": ("acticap_for_liveamp_cla-zip", "actiCap for LiveAmp 32/CLA-32.bvef"),
    "CLACS-32": (
        "acticap_snap_for_liveamp_clacs-zip",
        "actiCap_snap_for_LiveAmp_CLACS/CLACS-32.bvef",
    ),
    "CMA-128_NO_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 128 Channel/actiCHamp/CMA-128_NO_REF.bvef",
    ),
    "CMA-128_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 128 Channel/BrainAmp/CMA-128_REF.bvef",
    ),
    "CMA-160_NO_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 160 Channel/actiCHamp/CMA-160_NO_REF.bvef",
    ),
    "CMA-160_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 160 Channel/BrainAmp/CMA-160_REF.bvef",
    ),
    "CMA-21_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 21 Channel/BrainAmp/CMA-21_REF.bvef",
    ),
    "CMA-32_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 32 Channel/BrainAmp/CMA-32_REF.bvef",
    ),
    "CMA-64_NO_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 64 Channel/actiCHamp/CMA-64_NO_REF.bvef",
    ),
    "CMA-64_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 64 Channel/BrainAmp/CMA-64_REF.bvef",
    ),
    "CMA-96_NO_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 96 Channel/actiCHamp/CMA-96_NO_REF.bvef",
    ),
    "CMA-96_REF": (
        "acticap_electrode_cap_cma-zip",
        "actiCAP UOL 96 Channel/BrainAmp/CMA-96_REF.bvef",
    ),
    "GACS-128_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-128/CACS-128_NO_REF.bvef",
    ),
    "GACS-128_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-128/CACS-128_REF.bvef",
    ),
    "GACS-160_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-160/CACS-160_NO_REF.bvef",
    ),
    "GACS-160_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-160/CACS-160_REF.bvef",
    ),
    "GACS-21_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS_21/CACS-21_REF.bvef",
    ),
    "GACS-32_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-32/CACS-32_REF.bvef",
    ),
    "GACS-64_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-64/CACS-64_NO_REF.bvef",
    ),
    "GACS-64_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-64/CACS-64_REF.bvef",
    ),
    "GACS-96_NO_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for actiChamp_Plus/CACS-96/CACS-96_NO_REF.bvef",
    ),
    "GACS-96_REF": (
        "acticap_snap_cacs_cas-zip-3",
        "actiCap_slim_for BrainAmpDC/CACS-96/CACS-96_REF.bvef",
    ),
    "LC-32": ("livecap_lc-zip", "LiveCap_LC/LiveCap for LiveAmp 32/LC-32.bvef"),
    "LC-64": ("livecap_lc-zip", "LiveCap_LC/LiveCap for LiveAmp 64/LC-64.bvef"),
    "LC-SL-32_Ch1-24": (
        "livecap_lc-sl-zip",
        "LiveCap_LC-SL/LiveCAP sleep 24 + 8/LC-SL-32_Ch1-24.bvef",
    ),
    "RNP-AP-128": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for actiCHamp Plus_RNP-AP/RNP-AP-128_with_FCz/RNP-AP-128.bvef",
    ),
    "RNP-AP-160": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for actiCHamp Plus_RNP-AP/RNP-AP-160_with_FCz_Iz/RNP-AP-160.bvef",
    ),
    "RNP-AP-64": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for actiCHamp Plus_RNP-AP/RNP-AP-64_with_FCz/RNP-AP-64.bvef",
    ),
    "RNP-AP-96": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for actiCHamp Plus_RNP-AP/RNP-AP-96_with_FCz/RNP-AP-96.bvef",
    ),
    "RNP-BA-128": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for BrainAmp_RNP-BA/RNP-BA-128.bvef",
    ),
    "RNP-BA-32": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for BrainAmp_RNP-BA/RNP-BA-32.bvef",
    ),
    "RNP-BA-64": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for BrainAmp_RNP-BA/RNP-BA-64.bvef",
    ),
    "RNP-BA-96": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for BrainAmp_RNP-BA/RNP-BA-96.bvef",
    ),
    "RNP-BA-MR3-128": ("r-net_mr_rnp-ba-mr3-zip", "R-Net MR/RNP-BA-MR3-128.bvef"),
    "RNP-BA-MR3-32": ("r-net_mr_rnp-ba-mr3-zip", "R-Net MR/RNP-BA-MR3-32.bvef"),
    "RNP-BA-MR3-64": ("r-net_mr_rnp-ba-mr3-zip", "R-Net MR/RNP-BA-MR3-64.bvef"),
    "RNP-BA-MR3-96": ("r-net_mr_rnp-ba-mr3-zip", "R-Net MR/RNP-BA-MR3-96.bvef"),
    "RNP-LA-32": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for LiveAmp_RNP-LA/RNP-LA-32.bvef",
    ),
    "RNP-LA-64": (
        "r-net_rnp-ap_rnp-ba_rnp-la-zip",
        "R-Net for LiveAmp_RNP-LA/RNP-LA-64.bvef",
    ),
    "TWIST-32_REF": (
        "acticap_xpress_twist-zip",
        "actiCAP Xpress Twist 32/actiCAP Xpress Twist for BrainAmp/Twist-32_REF.bvef",
    ),
}

ZIPS = {
    "acticap_cac-zip": "21ce244d17520ceae274e372fd91986066763876594742ddce653c363a6a4177",
    "acticap_electrode_cap_cap-zip": "74b8d6091217f31e839816b36ead330271234035f07dc9c860d2b0419f5da6df",
    "acticap_electrode_cap_cma-zip": "a881576618ef54fb28063edee6eaa1fa9f2a55047fdf3f662aa560658adbd06e",
    "acticap_for_liveamp_cla-zip": "804113e996fb039d23db640e6746fa5950ab804eed073429f1d6f73dcca74711",
    "acticap_slim_asp-zip": "5bc473763552fb9bb3e3c7c358fee7d7791754b8aa44154d20ce6fc39ee1b096",
    "acticap_slim_aspg": "7f11f45daee0410538915d4a327ca16e2e2ff3e7d163f497a330316eb8965e45",
    "acticap_slim_for_actichamp_as-zip": "76421e7fa3b6052554b9b0650e0c7e2faf8a7c5134a92ac1d5d5388f91ed975b",
    "acticap_slim_for_actichamp_as-zip-2": "0647dd02dcaf1d886a688089c9c761ab6a2566097dd07655ceaaffd8c935c534",
    "acticap_snap_cacs_cas-zip-3": "d56a8924371e3fadd739ed8d7dd7b9750fbc283e4de41e79dba3cf2a031137a4",
    "acticap_snap_for_liveamp_clacs-zip": "1fa7284639b603461ac97fdb0cfb8702557608ed68b2197d5f7d10eefb4e3b32",
    "acticap_xpress_twist-zip": "dbc0bd037dbadbeb2fc5efc0c9d15381226e1326c0a77f96e80704e0424bd216",
    "braincap_bc-zip": "e4c78c52f26577e1d52e23fc66534b77a0f3de222db61884354652df28192bec",
    "braincap_meg-zip": "dbf65808bc046ce47bd0c88a32c7a02d0b5711e815ebe94a1a4bbcbd49337881",
    "braincap_mr-zip": "71600eb7bb93e2dee654d7b59585abcbd35bf9e217951d255105a3294ff0e139",
    "braincap_mr3-zip": "d7a5574f90d459e9dfe695b558705d205c1ff52d35bf93a8e40668404fcdc1d0",
    "braincap_mr3_sleep-zip": "ffd6dbe9995f825018a8b9d5122f596a51ec03f1ecb2fb40d4b0553e0c836774",
    "braincap_mr_sleep-zip": "c72473b8c05755df440dfdbd22185a593367e5dd0a20581da4981fee99222627",
    "braincap_sleep_bca-sl_bc-sl-zip": "c934cb7d91b3c45d2ccbdee3c43cfda86dfe6430763e724f242ab63bae11d5ff",
    "braincap_tms-zip": "6ada1aa4d1b43ced402ab768263b3acac3f9480dc94abd4c2eb1479b8c6a3c52",
    "livecap_lc-sl-zip": "a9c0faa61d1c721c57a46476df682498342308c6e181e9cd2b1bb68f76cedd86",
    "livecap_lc-zip": "5dae1fce524b181527f0ef692059e8db8a838aac0a6838e7e8a2c96d25c50154",
    "r-net_mr_rnp-ba-mr3-zip": "0c9b0a1b99f43c4d8bbf539bab992710f985c0630175ddb72e55d98797e6e75e",
    "r-net_rnp-ap_rnp-ba_rnp-la-zip": "6598337ce5ffcb222a6519b1ccb9e0881b23bdca9ec028fb3c073a73ac151eb3",
}


class Cap(enum.Enum):
    """A Brain Products cap by the code printed on it, e.g., ``Cap.CAC_64``."""

    AS_128_NO_REF = "AS-128_NO_REF"
    AS_128_REF = "AS-128_REF"
    AS_160_NO_REF = "AS-160_NO_REF"
    AS_160_REF = "AS-160_REF"
    AS_32_REF = "AS-32_REF"
    AS_64_NO_REF = "AS-64_NO_REF"
    AS_64_REF = "AS-64_REF"
    AS_96_NO_REF = "AS-96_NO_REF"
    AS_96_REF = "AS-96_REF"
    ASG_128_NO_REF = "ASG-128_NO_REF"
    ASG_128_REF = "ASG-128_REF"
    ASG_160_NO_REF = "ASG-160_NO_REF"
    ASG_160_REF = "ASG-160_REF"
    ASG_32_REF = "ASG-32_REF"
    ASG_64_NO_REF = "ASG-64_NO_REF"
    ASG_64_REF = "ASG-64_REF"
    ASG_96_NO_REF = "ASG-96_NO_REF"
    ASG_96_REF = "ASG-96_REF"
    ASP_128_NO_REF = "ASP-128_NO_REF"
    ASP_128_REF = "ASP-128_REF"
    ASP_160_NO_REF = "ASP-160_NO_REF"
    ASP_32_REF = "ASP-32_REF"
    ASP_64_NO_REF = "ASP-64_NO_REF"
    ASP_64_REF = "ASP-64_REF"
    ASP_96_NO_REF = "ASP-96_NO_REF"
    ASP_96_REF = "ASP-96_REF"
    ASPG_128_NO_REF = "ASPG-128_NO_REF"
    ASPG_128_REF = "ASPG-128_REF"
    ASPG_160_NO_REF = "ASPG-160_NO_REF"
    ASPG_32_REF = "ASPG-32_REF"
    ASPG_64_NO_REF = "ASPG-64_NO_REF"
    ASPG_64_REF = "ASPG-64_REF"
    ASPG_96_NO_REF = "ASPG-96_NO_REF"
    ASPG_96_REF = "ASPG-96_REF"
    BC_128 = "BC-128"
    BC_22 = "BC-22"
    BC_256 = "BC-256"
    BC_32 = "BC-32"
    BC_64 = "BC-64"
    BC_96 = "BC-96"
    BC_MEG_128 = "BC-MEG-128"
    BC_MEG_32 = "BC-MEG-32"
    BC_MEG_64 = "BC-MEG-64"
    BC_MR_128 = "BC-MR-128"
    BC_MR_32 = "BC-MR-32"
    BC_MR_64 = "BC-MR-64"
    BC_MR_96 = "BC-MR-96"
    BC_MR3_128 = "BC-MR3-128"
    BC_MR3_32 = "BC-MR3-32"
    BC_MR3_64 = "BC-MR3-64"
    BC_MR3_96 = "BC-MR3-96"
    BC_MRS_15 = "BC-MRS-15"
    BC_MRS_32 = "BC-MRS-32"
    BC_MRS_64 = "BC-MRS-64"
    BC_MRS3_15 = "BC-MRS3-15"
    BC_MRS3_32 = "BC-MRS3-32"
    BC_MRS3_64 = "BC-MRS3-64"
    BC_SL_128 = "BC-SL-128"
    BC_SL_32 = "BC-SL-32"
    BC_SL_64 = "BC-SL-64"
    BC_TMS_128 = "BC-TMS-128"
    BC_TMS_32 = "BC-TMS-32"
    BC_TMS_64 = "BC-TMS-64"
    BC_TMS_96 = "BC-TMS-96"
    BCA_SL_128 = "BCA-SL-128"
    BCA_SL_32 = "BCA-SL-32"
    BCA_SL_64 = "BCA-SL-64"
    CAC_128 = "CAC-128"
    CAC_21 = "CAC-21"
    CAC_32 = "CAC-32"
    CAC_64 = "CAC-64"
    CAC_96 = "CAC-96"
    CACS_128_NO_REF = "CACS-128_NO_REF"
    CACS_128_REF = "CACS-128_REF"
    CACS_160_NO_REF = "CACS-160_NO_REF"
    CACS_160_REF = "CACS-160_REF"
    CACS_21_REF = "CACS-21_REF"
    CACS_32_REF = "CACS-32_REF"
    CACS_64_NO_REF = "CACS-64_NO_REF"
    CACS_64_REF = "CACS-64_REF"
    CACS_96_NO_REF = "CACS-96_NO_REF"
    CACS_96_REF = "CACS-96_REF"
    CAP_128 = "CAP-128"
    CAP_160 = "CAP-160"
    CAP_64 = "CAP-64"
    CAP_96 = "CAP-96"
    CAS_128_NO_REF = "CAS-128_NO_REF"
    CAS_128_REF = "CAS-128_REF"
    CAS_160_NO_REF = "CAS-160_NO_REF"
    CAS_160_REF = "CAS-160_REF"
    CAS_21_REF = "CAS-21_REF"
    CAS_32_REF = "CAS-32_REF"
    CAS_64_NO_REF = "CAS-64_NO_REF"
    CAS_64_REF = "CAS-64_REF"
    CAS_96_NO_REF = "CAS-96_NO_REF"
    CAS_96_REF = "CAS-96_REF"
    CLA_32 = "CLA-32"
    CLACS_32 = "CLACS-32"
    CMA_128_NO_REF = "CMA-128_NO_REF"
    CMA_128_REF = "CMA-128_REF"
    CMA_160_NO_REF = "CMA-160_NO_REF"
    CMA_160_REF = "CMA-160_REF"
    CMA_21_REF = "CMA-21_REF"
    CMA_32_REF = "CMA-32_REF"
    CMA_64_NO_REF = "CMA-64_NO_REF"
    CMA_64_REF = "CMA-64_REF"
    CMA_96_NO_REF = "CMA-96_NO_REF"
    CMA_96_REF = "CMA-96_REF"
    GACS_128_NO_REF = "GACS-128_NO_REF"
    GACS_128_REF = "GACS-128_REF"
    GACS_160_NO_REF = "GACS-160_NO_REF"
    GACS_160_REF = "GACS-160_REF"
    GACS_21_REF = "GACS-21_REF"
    GACS_32_REF = "GACS-32_REF"
    GACS_64_NO_REF = "GACS-64_NO_REF"
    GACS_64_REF = "GACS-64_REF"
    GACS_96_NO_REF = "GACS-96_NO_REF"
    GACS_96_REF = "GACS-96_REF"
    LC_32 = "LC-32"
    LC_64 = "LC-64"
    LC_SL_32_CH1_24 = "LC-SL-32_Ch1-24"
    RNP_AP_128 = "RNP-AP-128"
    RNP_AP_160 = "RNP-AP-160"
    RNP_AP_64 = "RNP-AP-64"
    RNP_AP_96 = "RNP-AP-96"
    RNP_BA_128 = "RNP-BA-128"
    RNP_BA_32 = "RNP-BA-32"
    RNP_BA_64 = "RNP-BA-64"
    RNP_BA_96 = "RNP-BA-96"
    RNP_BA_MR3_128 = "RNP-BA-MR3-128"
    RNP_BA_MR3_32 = "RNP-BA-MR3-32"
    RNP_BA_MR3_64 = "RNP-BA-MR3-64"
    RNP_BA_MR3_96 = "RNP-BA-MR3-96"
    RNP_LA_32 = "RNP-LA-32"
    RNP_LA_64 = "RNP-LA-64"
    TWIST_32_REF = "TWIST-32_REF"


def read_bvef(
    cap: Cap | str | Path, head_size: float = 0.095
) -> mne.channels.DigMontage:
    """The montage of a cap: a :class:`Cap`, e.g., ``Cap.CAC_64``, or your own .bvef file.

    The reference electrode is called "REF" in these files; where it sits at FCz it is renamed
    "FCz", so you can add it back with :func:`mnez.preprocessing.set_average_reference`.
    """
    path = _path(cap)
    montage = mne.channels.read_custom_montage(path, head_size=head_size)
    montage.rename_channels({e.findtext("Name"): _name(e) for e in _electrodes(path)})
    return montage


def fetch(cap: Cap) -> Path:
    """The path of the cap's .bvef file, downloaded first if needed."""
    slug, member = FILES[Cap(cap).value]
    unzipped = pooch.retrieve(
        URL.format(slug),
        known_hash=f"sha256:{ZIPS[slug]}",
        fname=f"{slug}.zip",
        path=pooch.os_cache("mnez") / "caps",
        processor=pooch.Unzip(members=[member]),
        # pooch's hint expects its Downloader protocol, which HTTPDownloader fulfils
        downloader=pooch.HTTPDownloader(  # pyrefly: ignore[bad-argument-type]
            headers={"User-Agent": "mnez"}, progressbar=False
        ),
    )
    return Path(unzipped[0])


def get_sets(cap: Cap | str | Path, size: int = 32) -> dict[str, list[str | None]]:
    """The electrode sets of a cap, e.g., ``get_sets(Cap.CAC_64)`` gives
    ``{"channels 1-32": ["Fp1", "Fp2", ...], "channels 33-64": ["AF7", "AF3", ...]}``.

    A set is ``size`` hardware channels in a row (one amplifier or splitter box), in plug order.
    An unused socket is None, so the k-th entries of two sets always belong to the same socket.
    """
    sets: dict[str, list[str | None]] = {}
    for name, number in sorted(
        _hardware_numbers(cap).items(), key=lambda item: item[1]
    ):
        first = (number - 1) // size * size
        key = f"channels {first + 1}-{first + size}"
        if key not in sets:
            sets[key] = [None] * size
        sets[key][number - 1 - first] = name
    return sets


def _hardware_numbers(cap):
    """Each electrode's hardware channel number, for the electrodes that have one."""
    return {
        _name(e): int(number)
        for e in _electrodes(cap)
        if (number := e.findtext("Number"))
    }


def _path(cap):
    return fetch(cap) if isinstance(cap, Cap) else Path(cap)


def _electrodes(cap):
    return list(ElementTree.parse(_path(cap)).iter("Electrode"))


def _name(electrode):
    """The electrode's name; "FCz" for a reference electrode that sits at FCz."""
    name = electrode.findtext("Name")
    at_fcz = (
        round(float(electrode.findtext("Theta"))),
        round(float(electrode.findtext("Phi"))),
    ) in ((23, 90), (-23, -90))
    return "FCz" if name in ("REF", "FCz Ref") and at_fcz else name

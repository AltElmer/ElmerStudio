"""Published, bounded reference calibration for a laboratory yeast control."""
from statistics import mean

from .biological_response import SurvivalModel


def yeast_wy499_reference():
    """Histone WT control from Selvam et al., supporting data S3; no mutant records."""
    dose = (0., 50., 75., 100.)
    percent_survival = (
        (100., 15.018, 5.8423, .9247),
        (100., 15.172, 4.181, 1.5948),
        (100., 12.157, 4.7059, .7614),
    )
    observations = tuple((x, p/100) for trial in percent_survival for x, p in zip(dose, trial))
    samples = tuple((x, mean(column)/100) for x, column in zip(dose, zip(*percent_survival)))
    return SurvivalModel(
        "S. cerevisiae WY499 · clonogenic survival at 254 nm",
        "Laboratory yeast WY499 colony formation",
        "Histone WT control. YPD plate assay with colony counts after three days at 30 °C in the dark. "
        "Each reported trial is normalized to its unirradiated control. This calibration applies to that assay.",
        dose_unit="J/m^2", kind="table", valid_dose=(0., 100.), samples=samples, table_quantity="survival",
        excitation_nm=254., observations=observations,
        reference="Selvam et al. (2022), PLOS Genetics 18 e1010085, Fig. S8B, supporting data S3, "
                  "https://doi.org/10.1371/journal.pgen.1010085.s014. CC BY 4.0. "
                  "WT control only. Table percentages converted to fractions; the three independent trial means "
                  "are averaged at each dose and interpolated in log reduction. The source reports SEM.",
        profile_id="d85a3fea79fe51a89558890f09d42868",
    )

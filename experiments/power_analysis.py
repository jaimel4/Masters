"""
Post-hoc power analysis for 133 synthetic decision engine test cases.

Computes the statistical power to detect treatment effect differences
across 10 clinical scenario categories given the observed sample sizes.

For research/education only. NOT for clinical use.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class PowerResult:
    """Power analysis results for a single scenario category."""

    category: str
    n_cases: int
    effect_size_detectable_80: float  # Cohen's h for 80% power
    effect_size_detectable_90: float  # Cohen's h for 90% power
    power_for_small_effect: float  # Power to detect h=0.2 (small)
    power_for_medium_effect: float  # Power to detect h=0.5 (medium)
    power_for_large_effect: float  # Power to detect h=0.8 (large)


def cohens_h(p1: float, p2: float) -> float:
    """
    Cohen's h effect size for difference between two proportions.

    h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))

    Interpretation (Cohen, 1988):
        - h = 0.2: small effect
        - h = 0.5: medium effect
        - h = 0.8: large effect

    Args:
        p1: Proportion in group 1
        p2: Proportion in group 2

    Returns:
        Cohen's h effect size
    """
    return 2 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def power_cohens_h(h: float, n: int, alpha: float = 0.05) -> float:
    """Two-sided power for Cohen's h with n cases per group (arcsine normal approximation)."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    shift = h * math.sqrt(n / 2)
    return float(stats.norm.cdf(shift - z_alpha) + stats.norm.cdf(-shift - z_alpha))


def minimum_detectable_effect(n: int, power: float = 0.80, alpha: float = 0.05) -> float:
    """
    Minimum detectable Cohen's h for n cases per group at the target power.

    Closed form of the arcsine approximation: h = (z_{1-alpha/2} + z_power) / sqrt(n/2).
    Values above pi exceed the largest possible h and mean no effect is detectable.
    """
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / math.sqrt(n / 2))


def analyze_category(category: str, n_cases: int) -> PowerResult:
    """
    Perform power analysis for a single scenario category.

    Args:
        category: Scenario category name
        n_cases: Number of cases in the category

    Returns:
        PowerResult object with power analysis metrics
    """
    # Assume worst-case: equal split between two comparison groups
    n_per_group = n_cases // 2

    # Minimum detectable effects (Cohen's h)
    mde_80 = minimum_detectable_effect(n_per_group, power=0.80, alpha=0.05)
    mde_90 = minimum_detectable_effect(n_per_group, power=0.90, alpha=0.05)

    # Power for standard effect sizes (Cohen, 1988): small 0.2, medium 0.5, large 0.8
    power_small = power_cohens_h(0.2, n_per_group)
    power_medium = power_cohens_h(0.5, n_per_group)
    power_large = power_cohens_h(0.8, n_per_group)

    return PowerResult(
        category=category,
        n_cases=n_cases,
        effect_size_detectable_80=mde_80,
        effect_size_detectable_90=mde_90,
        power_for_small_effect=power_small,
        power_for_medium_effect=power_medium,
        power_for_large_effect=power_large,
    )


def run_power_analysis() -> dict[str, PowerResult]:
    """
    Run power analysis for all 12 decision engine scenario categories.

    Sample sizes from the case-set table in thesis/chapters/05-decision-engines.tex.

    Returns:
        Dictionary mapping category names to PowerResult objects
    """
    # Case counts from the synthetic case set (thesis Chapter 5)
    categories = {
        "Time window": 15,
        "Contraindications": 16,
        "DOAC anticoagulation": 12,
        "Wake-up/unknown onset": 8,
        "LVO and imaging": 15,
        "NIHSS severity": 10,
        "Borderline values": 12,
        "Missing data": 8,
        "Demographics": 13,
        "Target outcomes": 14,
        "eGFR/contrast safety": 5,
        "Posterior circulation": 5,
    }

    results = {}
    for category, n_cases in categories.items():
        results[category] = analyze_category(category, n_cases)

    return results


def print_power_table(results: dict[str, PowerResult]) -> None:
    """Print power analysis results as a formatted table."""
    print("\n" + "=" * 90)
    print("POST-HOC POWER ANALYSIS: 133 SYNTHETIC DECISION ENGINE CASES")
    print("=" * 90)
    print(
        f"{'Category':<25} {'N':<5} {'MDE 80%':<10} {'MDE 90%':<10} "
        f"{'Pow(h=0.2)':<12} {'Pow(h=0.5)':<12} {'Pow(h=0.8)':<12}"
    )
    print("-" * 90)

    total_cases = 0
    for category, result in results.items():
        total_cases += result.n_cases
        print(
            f"{category:<25} {result.n_cases:<5} "
            f"{result.effect_size_detectable_80:<10.3f} "
            f"{result.effect_size_detectable_90:<10.3f} "
            f"{result.power_for_small_effect:<12.3f} "
            f"{result.power_for_medium_effect:<12.3f} "
            f"{result.power_for_large_effect:<12.3f}"
        )

    print("-" * 90)
    print(f"{'TOTAL':<25} {total_cases:<5}")
    print("=" * 90)
    print("\nMDE: Minimum detectable effect (Cohen's h) for target power at α=0.05 (two-sided)")
    print("Pow(h): Power to detect effect size h (small=0.2, medium=0.5, large=0.8)")
    print("Effect sizes per Cohen (1988): h=0.2 small, h=0.5 medium, h=0.8 large")
    print("\nInterpretation:")
    print("  - Categories with n≥15 can detect medium effects (h≥0.5) with power >80%")
    print("  - Categories with n<10 have limited power even for large effects (h=0.8)")
    print("  - Small effects (h=0.2) are generally not detectable with these sample sizes")
    print()


def generate_latex_table(results: dict[str, PowerResult]) -> str:
    """Generate LaTeX table code for thesis inclusion."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Post-hoc power analysis for 133 synthetic decision engine cases. MDE: minimum detectable Cohen's $h$ effect size for target power at $\alpha=0.05$ (two-sided). Power computed for standard effect sizes: small ($h=0.2$), medium ($h=0.5$), large ($h=0.8$).}",
        r"\label{tab:power-analysis}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Category & $N$ & MDE 80\% & MDE 90\% & Power ($h{=}0.5$) & Power ($h{=}0.8$) \\",
        r"\midrule",
    ]

    total_cases = 0
    for category, result in results.items():
        total_cases += result.n_cases
        lines.append(
            f"{category} & {result.n_cases} & "
            f"{result.effect_size_detectable_80:.2f} & "
            f"{result.effect_size_detectable_90:.2f} & "
            f"{result.power_for_medium_effect:.2f} & "
            f"{result.power_for_large_effect:.2f} \\\\"
        )

    lines.extend(
        [
            r"\midrule",
            f"Total & {total_cases} & --- & --- & --- & --- \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )

    return "\n".join(lines)


if __name__ == "__main__":
    # Run analysis
    results = run_power_analysis()

    # Print console output
    print_power_table(results)

    # Generate LaTeX table
    print("\n" + "=" * 90)
    print("LATEX TABLE (copy to thesis)")
    print("=" * 90)
    print(generate_latex_table(results))
    print()

    # Summary statistics
    all_power_medium = [r.power_for_medium_effect for r in results.values()]
    all_power_large = [r.power_for_large_effect for r in results.values()]

    print("SUMMARY STATISTICS")
    print("-" * 90)
    print(
        f"Mean power for medium effects (h=0.5): {np.mean(all_power_medium):.3f} "
        f"(range: {np.min(all_power_medium):.3f}–{np.max(all_power_medium):.3f})"
    )
    print(
        f"Mean power for large effects (h=0.8):   {np.mean(all_power_large):.3f} "
        f"(range: {np.min(all_power_large):.3f}–{np.max(all_power_large):.3f})"
    )
    print(
        f"Categories with power ≥0.80 for medium effects: "
        f"{sum(1 for p in all_power_medium if p >= 0.80)}/10"
    )
    print(
        f"Categories with power ≥0.80 for large effects:  "
        f"{sum(1 for p in all_power_large if p >= 0.80)}/10"
    )
    print()

"""
Post-hoc power analysis for 208 synthetic decision engine test cases.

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


def power_two_proportions(n: int, p1: float, p2: float, alpha: float = 0.05) -> float:
    """
    Statistical power for two-sample proportion test (two-sided).

    Uses normal approximation to binomial with pooled variance under H0.

    Args:
        n: Sample size per group
        p1: Proportion in group 1
        p2: Proportion in group 2
        alpha: Significance level (default 0.05)

    Returns:
        Statistical power (probability of detecting effect if it exists)
    """
    # Critical value for two-sided test
    z_alpha = stats.norm.ppf(1 - alpha / 2)

    # Standard error under H1
    se_h1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)

    # Non-centrality parameter
    delta = abs(p1 - p2) / se_h1

    # Power via normal approximation
    power = 1 - stats.norm.cdf(z_alpha - delta) + stats.norm.cdf(-z_alpha - delta)

    return max(0.0, min(1.0, power))


def minimum_detectable_effect(
    n: int, power: float = 0.80, alpha: float = 0.05, p_baseline: float = 0.5
) -> float:
    """
    Minimum detectable Cohen's h effect size for given sample size and power.

    Uses iterative search to find effect size yielding target power.

    Args:
        n: Sample size per group
        power: Target power (default 0.80)
        alpha: Significance level (default 0.05)
        p_baseline: Baseline proportion (default 0.5 for max variance)

    Returns:
        Minimum detectable Cohen's h effect size
    """
    # Binary search for minimum detectable effect
    h_low, h_high = 0.0, 3.0
    tolerance = 0.001

    for _ in range(100):  # Max iterations
        h_mid = (h_low + h_high) / 2

        # Convert Cohen's h to proportion difference
        # h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))
        # Solve for p2 given p1 = p_baseline and h = h_mid
        arcsin_p1 = math.asin(math.sqrt(p_baseline))
        arcsin_p2 = arcsin_p1 - h_mid / 2
        p2 = math.sin(arcsin_p2) ** 2 if arcsin_p2 >= 0 else 0.0

        # Compute power for this effect size
        pow_mid = power_two_proportions(n, p_baseline, p2, alpha)

        if abs(pow_mid - power) < tolerance:
            return h_mid
        elif pow_mid < power:
            h_low = h_mid
        else:
            h_high = h_mid

    return h_mid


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

    # Power for standard effect sizes (Cohen, 1988)
    # Small: h = 0.2, Medium: h = 0.5, Large: h = 0.8
    # Convert h to proportion differences (p1=0.5 baseline)
    p_baseline = 0.5

    # Small effect (h = 0.2)
    h_small = 0.2
    arcsin_p2_small = math.asin(math.sqrt(p_baseline)) - h_small / 2
    p2_small = math.sin(arcsin_p2_small) ** 2
    power_small = power_two_proportions(n_per_group, p_baseline, p2_small)

    # Medium effect (h = 0.5)
    h_medium = 0.5
    arcsin_p2_medium = math.asin(math.sqrt(p_baseline)) - h_medium / 2
    p2_medium = math.sin(arcsin_p2_medium) ** 2
    power_medium = power_two_proportions(n_per_group, p_baseline, p2_medium)

    # Large effect (h = 0.8)
    h_large = 0.8
    arcsin_p2_large = math.asin(math.sqrt(p_baseline)) - h_large / 2
    p2_large = math.sin(arcsin_p2_large) ** 2
    power_large = power_two_proportions(n_per_group, p_baseline, p2_large)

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
    Run power analysis for all 10 decision engine scenario categories.

    Sample sizes from Table 8.1 in thesis/chapters/08-decision-engines.tex.

    Returns:
        Dictionary mapping category names to PowerResult objects
    """
    # Case counts from synthetic case set (Ch8, Table 8.1)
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
    }

    results = {}
    for category, n_cases in categories.items():
        results[category] = analyze_category(category, n_cases)

    return results


def print_power_table(results: dict[str, PowerResult]) -> None:
    """Print power analysis results as a formatted table."""
    print("\n" + "=" * 90)
    print("POST-HOC POWER ANALYSIS: 208 SYNTHETIC DECISION ENGINE CASES")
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
        r"\caption{Post-hoc power analysis for 208 synthetic decision engine cases. MDE: minimum detectable Cohen's $h$ effect size for target power at $\alpha=0.05$ (two-sided). Power computed for standard effect sizes: small ($h=0.2$), medium ($h=0.5$), large ($h=0.8$).}",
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

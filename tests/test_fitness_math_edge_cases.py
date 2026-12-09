"""
Day 1 Test Batch — PulseFit Backend Deterministic Fitness Math & Atwater Guardrail Edge Cases
============================================================================================
100% offline deterministic boundary, clamping, fallback, and error-recovery tests for:
- `fitness_math.py` (BMR/TDEE/auto_macros, 1RM formulas, progressive overload, adaptive rest,
  consistency/streaks, muscle frequency, workout intensity, Navy body fat & BMI, MET burn,
  Shannon entropy volume balance, and non-finite helper safety).
- `nutrition_router.py` (`calculate_atwater_energy` and `apply_atwater_guardrails`).
"""

import math
from datetime import datetime, timedelta

import pytest

from fitness_math import (
    ActivityLevel,
    CalorieBurnResult,
    ConsistencyResult,
    FitnessGoal,
    FrequencyStatus,
    IntensityLevel,
    Sex,
    _r1,
    adaptive_rest_from_intensity,
    adaptive_rest_from_reps,
    analyze_muscle_frequency,
    auto_macros,
    body_composition,
    brzycki_1rm,
    calculate_bmi,
    calculate_bmr,
    calculate_consistency,
    calculate_tdee,
    epley_1rm,
    estimate_1rm,
    estimate_workout_burn,
    navy_body_fat,
    progressive_overload,
    training_zone_label,
    volume_balance_score,
    workout_intensity,
)
from nutrition_router import apply_atwater_guardrails, calculate_atwater_energy


# ---------------------------------------------------------------------------
# 1. Non-finite helper, BMR / TDEE & auto_macros clamping
# ---------------------------------------------------------------------------


class TestBmrTdeeAndMacroClamping:
    def test_r1_handles_non_finite_values_safely(self):
        assert _r1(float("nan")) == 0.0
        assert _r1(float("inf")) == 0.0
        assert _r1(float("-inf")) == 0.0
        assert _r1(12.349) == 12.3

    def test_male_female_bmr_exact_166_kcal_offset(self):
        male = calculate_bmr(72.0, 175.0, 28, Sex.MALE)
        female = calculate_bmr(72.0, 175.0, 28, Sex.FEMALE)
        assert male - female == pytest.approx(166.0, abs=1e-9)

    def test_tdee_all_activity_multipliers(self):
        bmr = calculate_bmr(80.0, 180.0, 25, Sex.MALE)
        expected = {
            ActivityLevel.SEDENTARY: bmr * 1.2,
            ActivityLevel.LIGHT: bmr * 1.375,
            ActivityLevel.MODERATE: bmr * 1.55,
            ActivityLevel.ACTIVE: bmr * 1.725,
            ActivityLevel.ATHLETE: bmr * 1.9,
        }
        for level, exp in expected.items():
            assert calculate_tdee(80.0, 180.0, 25, Sex.MALE, level) == pytest.approx(exp)

    def test_auto_macros_clamps_to_1200_kcal_safety_floor(self):
        # 40kg, 150cm, 60yo sedentary female in fat loss -> raw target ~551.8 kcal
        res = auto_macros(
            weight_kg=40.0,
            height_cm=150.0,
            age_years=60,
            sex=Sex.FEMALE,
            activity=ActivityLevel.SEDENTARY,
            goal=FitnessGoal.FAT_LOSS,
        )
        assert res.tdee < 1200.0
        assert res.calories == 1200.0
        assert res.goal_adjustment == -500
        # 30% P (90g), 40% C (120g), 30% F (40g)
        assert res.protein_g == 90.0
        assert res.carbs_g == 120.0
        assert res.fat_g == 40.0

    def test_auto_macros_clamps_to_10000_kcal_ceiling(self):
        # Extreme athlete bulking -> raw target > 10000 kcal
        res = auto_macros(
            weight_kg=400.0,
            height_cm=220.0,
            age_years=20,
            sex=Sex.MALE,
            activity=ActivityLevel.ATHLETE,
            goal=FitnessGoal.BULKING,
        )
        assert res.tdee > 10000.0
        assert res.calories == 10000.0
        assert res.goal_adjustment == 500

    def test_auto_macros_custom_keto_split_and_all_goals(self):
        res = auto_macros(
            weight_kg=80.0,
            height_cm=180.0,
            age_years=30,
            sex=Sex.MALE,
            activity=ActivityLevel.MODERATE,
            goal=FitnessGoal.MILD_BULK,
            protein_pct=0.35,
            carbs_pct=0.05,
            fat_pct=0.60,
        )
        assert res.goal_adjustment == 250
        atwater = res.protein_g * 4 + res.carbs_g * 4 + res.fat_g * 9
        assert abs(atwater - res.calories) <= 2.0


# ---------------------------------------------------------------------------
# 2. 1RM Formulas & Boundary Transitions
# ---------------------------------------------------------------------------


class TestOneRepMaxBoundaries:
    def test_negative_or_zero_inputs_return_zero(self):
        for fn in (epley_1rm, brzycki_1rm, estimate_1rm):
            assert fn(-100.0, 5) == 0.0
            assert fn(100.0, -3) == 0.0
            assert fn(0.0, 0) == 0.0

    def test_single_rep_returns_exact_weight(self):
        assert epley_1rm(142.5, 1) == 142.5
        assert brzycki_1rm(142.5, 1) == 142.5
        assert estimate_1rm(142.5, 1) == 142.5

    def test_brzycki_denominator_non_positive_falls_back_to_epley(self):
        # At reps=37, 1.0278 - 0.0278*37 = -0.0008 <= 0 -> falls back to Epley
        assert brzycki_1rm(100.0, 37) == epley_1rm(100.0, 37)
        assert brzycki_1rm(100.0, 50) == epley_1rm(100.0, 50)
        # At reps=36, denominator is positive (0.027), so Brzycki does not fall back
        assert brzycki_1rm(100.0, 36) != epley_1rm(100.0, 36)

    def test_estimate_1rm_boundary_at_10_vs_11_reps(self):
        assert estimate_1rm(100.0, 10) == brzycki_1rm(100.0, 10)
        assert estimate_1rm(100.0, 11) == epley_1rm(100.0, 11)


# ---------------------------------------------------------------------------
# 3. Progressive Overload & Adaptive Rest Boundaries
# ---------------------------------------------------------------------------


class TestOverloadAndRestBoundaries:
    def test_progressive_overload_pr_threshold_and_maintained(self):
        # Negative previous volume treated as first session
        neg_prev = progressive_overload(2000.0, -500.0)
        assert neg_prev.is_first_session is True
        assert neg_prev.label == "First Session"

        # Exactly 0% change
        eq = progressive_overload(4000.0, 4000.0)
        assert eq.overload_pct == 0.0
        assert eq.label == "0% (Maintained)"
        assert eq.is_positive is False
        assert eq.is_pr is False

        # +4.9% is positive, NOT PR
        below_pr = progressive_overload(1049.0, 1000.0)
        assert below_pr.overload_pct == 4.9
        assert below_pr.is_positive is True
        assert below_pr.is_pr is False
        assert below_pr.label == "+4.9%"

        # Exact +5.0% triggers PR
        exact_pr = progressive_overload(1050.0, 1000.0)
        assert exact_pr.overload_pct == 5.0
        assert exact_pr.is_positive is True
        assert exact_pr.is_pr is True
        assert "PR" in exact_pr.label

        # Negative overload formatting
        drop = progressive_overload(900.0, 1000.0)
        assert drop.overload_pct == -10.0
        assert drop.is_positive is False
        assert drop.label == "−10.0%"

    def test_adaptive_rest_from_reps_and_training_zone_exact_boundaries(self):
        cases = [
            (15, 60, "Endurance"),
            (14, 90, "Hypertrophy"),
            (8, 90, "Hypertrophy"),
            (7, 150, "Strength"),
            (4, 150, "Strength"),
            (3, 240, "Power"),
            (1, 240, "Power"),
        ]
        for reps, expected_rest, expected_zone in cases:
            assert adaptive_rest_from_reps(reps) == expected_rest
            assert training_zone_label(reps) == expected_zone

    def test_adaptive_rest_from_intensity_clamping_and_fallback(self):
        # Missing or non-positive 1RM falls back to rep-based rest
        assert adaptive_rest_from_intensity(80.0, 10, None) == 90
        assert adaptive_rest_from_intensity(80.0, 5, 0.0) == 150
        assert adaptive_rest_from_intensity(80.0, 2, -100.0) == 240

        # Zero weight yields 30s raw -> clamped to 45s minimum
        assert adaptive_rest_from_intensity(0.0, 5, 100.0) == 45

        # Weight exceeding 1RM clamps pct to 1.0 -> 30 + 150 = 180s
        assert adaptive_rest_from_intensity(150.0, 1, 100.0) == 180


# ---------------------------------------------------------------------------
# 4. Consistency Streaks, Labels & Muscle Frequency
# ---------------------------------------------------------------------------


class TestConsistencyAndMuscleFrequency:
    def test_consistency_deduplicates_same_day_sessions_and_breaks_on_gap(self):
        now = datetime(2026, 10, 21, 18, 0)  # Wednesday
        dates = [
            datetime(2026, 10, 21, 7, 0),
            datetime(2026, 10, 21, 19, 0),   # duplicate day
            datetime(2026, 10, 20, 10, 0),   # Tuesday
            datetime(2026, 10, 18, 10, 0),   # Sunday (1-day gap on Monday Oct 19)
            datetime(2026, 9, 20, 10, 0),    # >28 days before Oct 21 -> excluded from last_28
        ]
        res = calculate_consistency(dates, target_per_week=4, now=now)
        assert res.current_streak == 2  # Oct 21 + Oct 20
        assert res.workouts_this_week == 2  # Mon Oct 19..Wed Oct 21 (Oct 18 was Sunday)
        assert res.last_28_sessions == 3  # Oct 21, Oct 20, Oct 18

    def test_consistency_streak_zero_when_last_workout_two_days_ago(self):
        now = datetime(2026, 10, 24)
        res = calculate_consistency([datetime(2026, 10, 22)], target_per_week=0, now=now)
        assert res.current_streak == 0
        assert res.consistency_pct == 0.0  # Safe against target_per_week=0

    def test_consistency_label_thresholds(self):
        assert ConsistencyResult(0, 0, 90.0, 0, 4).label == "Elite"
        assert ConsistencyResult(0, 0, 75.0, 0, 4).label == "Strong"
        assert ConsistencyResult(0, 0, 50.0, 0, 4).label == "Decent"
        assert ConsistencyResult(0, 0, 25.0, 0, 4).label == "Building"
        assert ConsistencyResult(0, 0, 24.9, 0, 4).label == "Getting Started"

    def test_analyze_muscle_frequency_all_tiers_and_short_window_clamp(self):
        now = datetime(2026, 10, 24)
        # 28 days = 4 weeks
        sessions = (
            [(now - timedelta(days=i), ["chest", "Chest"]) for i in range(4)]  # 4 unique sessions -> 1.0/wk (undertrained)
            + [(now - timedelta(days=i), ["Back"]) for i in range(6)]          # 6/4 = 1.5/wk (optimal)
            + [(now - timedelta(days=i), ["Legs"]) for i in range(13)]         # 13/4 = 3.2/wk (overreaching)
        )
        # Note: ["chest", "Chest"] has distinct case strings so set() yields 2 entries before lowering.
        # Verify single-case deduplication explicitly on Back/Shoulders instead, and case normalization on Core.
        clean_sessions = (
            [(now - timedelta(days=i), ["core"]) for i in range(4)]            # 4/4 = 1.0 -> undertrained
            + [(now - timedelta(days=i), ["Back", "Back"]) for i in range(6)]  # deduplicated -> 6/4 = 1.5 -> optimal
            + [(now - timedelta(days=i), ["Legs"]) for i in range(13)]         # 13/4 = 3.2 -> overreaching
        )
        results = analyze_muscle_frequency(clean_sessions, window_days=28)
        by_muscle = {r.muscle: r for r in results}

        assert by_muscle["Chest"].status == FrequencyStatus.NEGLECTED
        assert by_muscle["Core"].frequency_per_week == 1.0
        assert by_muscle["Core"].status == FrequencyStatus.UNDERTRAINED
        assert by_muscle["Back"].sessions_hit == 6
        assert by_muscle["Back"].status == FrequencyStatus.OPTIMAL
        assert by_muscle["Legs"].status == FrequencyStatus.OVERREACHING

        # Window < 7 days clamps to at least 1.0 week
        short = analyze_muscle_frequency([(now, ["Chest"])], window_days=2)
        chest_short = next(r for r in short if r.muscle == "Chest")
        assert chest_short.frequency_per_week == 1.0


# ---------------------------------------------------------------------------
# 5. Workout Intensity, Body Composition, MET Burn & Volume Balance
# ---------------------------------------------------------------------------


class TestIntensityBodyCompBurnAndBalance:
    def test_workout_intensity_zero_duration_and_all_tiers(self):
        zero = workout_intensity(5000.0, 0)
        assert zero.vli == 0
        assert zero.level == IntensityLevel.LIGHT

        assert workout_intensity(499.0, 10 * 60).level == IntensityLevel.LIGHT     # 49.9
        assert workout_intensity(500.0, 10 * 60).level == IntensityLevel.MODERATE  # 50.0
        assert workout_intensity(1500.0, 10 * 60).level == IntensityLevel.HARD     # 150.0
        assert workout_intensity(3000.0, 10 * 60).level == IntensityLevel.BRUTAL   # 300.0

    def test_bmi_and_navy_body_fat_invalid_and_clamping(self):
        assert calculate_bmi(0.0, 180.0) == 0.0
        assert calculate_bmi(80.0, 0.0) == 0.0

        # Female without hip_cm or invalid measurements -> 0.0
        assert navy_body_fat(Sex.FEMALE, 75.0, 32.0, 165.0, hip_cm=None) == 0.0
        assert navy_body_fat(Sex.FEMALE, 75.0, 32.0, 165.0, hip_cm=0.0) == 0.0

        # Valid female calculation produces deterministic fat/lean split (fat + lean ≈ total weight)
        comp = body_composition(62.0, 165.0, Sex.FEMALE, waist_cm=72.0, neck_cm=32.0, hip_cm=96.0)
        assert comp.bmi_category == "Normal"
        assert 2.0 <= comp.body_fat_pct <= 60.0
        assert comp.fat_mass_kg + comp.lean_mass_kg == pytest.approx(62.0, abs=0.2)

        # Clamping bounds [2.0, 60.0]
        assert navy_body_fat(Sex.MALE, 35.1, 35.0, 220.0) == 2.0
        assert navy_body_fat(Sex.MALE, 200.0, 25.0, 140.0) == 60.0

    def test_body_composition_bmi_categories(self):
        assert body_composition(50.0, 180.0, Sex.MALE, 75.0, 36.0).bmi_category == "Underweight"
        assert body_composition(72.0, 180.0, Sex.MALE, 80.0, 38.0).bmi_category == "Normal"
        assert body_composition(88.0, 180.0, Sex.MALE, 90.0, 39.0).bmi_category == "Overweight"
        assert body_composition(110.0, 180.0, Sex.MALE, 105.0, 41.0).bmi_category == "Obese"

    def test_estimate_workout_burn_modes_and_invalid_inputs(self):
        assert estimate_workout_burn(0.0, 3600) == CalorieBurnResult(0, 0, 0, 0)
        assert estimate_workout_burn(80.0, -60) == CalorieBurnResult(0, 0, 0, 0)

        # Default active_seconds=None splits 45% active (MET 6.0) / 55% rest (MET 2.0) -> avg 3.8
        default_burn = estimate_workout_burn(80.0, 3600)
        assert default_burn.average_met == 3.8

        # Bodyweight mode uses MET 5.0 (lower active kcal than standard weightlifting MET 6.0)
        bw_burn = estimate_workout_burn(80.0, 3600, active_seconds=1800, is_bodyweight=True, is_high_intensity=True)
        wl_burn = estimate_workout_burn(80.0, 3600, active_seconds=1800)
        assert bw_burn.active_kcal < wl_burn.active_kcal
        assert bw_burn.average_met == 3.5  # (5.0*30 + 2.0*30)/60

    def test_volume_balance_ignores_non_positive_groups_and_scores_tiers(self):
        # Non-positive entries ignored -> single positive group => Single Focus (0)
        single = volume_balance_score({"Chest": 1000.0, "Back": 0.0, "Legs": -200.0})
        assert single.score == 0
        assert single.label == "Single Focus"
        assert single.dominant_muscle == "Chest"

        # 3 equal groups -> H = ln(3), score = ln(3)/ln(6)*100 ≈ 61.3 -> Moderate Imbalance
        three = volume_balance_score({"Chest": 1000.0, "Back": 1000.0, "Legs": 1000.0})
        assert 60.0 <= three.score <= 62.5
        assert three.label == "Moderate Imbalance"

        # 4 equal groups -> H = ln(4), score = ln(4)/ln(6)*100 ≈ 77.4 -> Good Balance
        four = volume_balance_score({"Chest": 1000.0, "Back": 1000.0, "Legs": 1000.0, "Core": 1000.0})
        assert 76.0 <= four.score <= 79.0
        assert four.label == "Good Balance"


# ---------------------------------------------------------------------------
# 6. Nutrition Atwater Guardrails Edge Cases
# ---------------------------------------------------------------------------


class TestNutritionAtwaterGuardrailsEdgeCases:
    def test_calculate_atwater_energy_precision(self):
        assert calculate_atwater_energy(0.0, 0.0, 0.0) == 0.0
        assert calculate_atwater_energy(25.25, 30.15, 10.1) == 312.5

    def test_apply_atwater_guardrails_clamps_confidence_and_skips_malformed_items(self):
        raw_items = [
            {
                "name": None,
                "portion_g": 120.0,
                "protein_g": 20.0,
                "carbs_g": 10.0,
                "fat_g": 5.0,
                "confidence": 0.01,  # clamps to 0.1
                "category": None,
            },
            {
                "name": "Corrupted Item",
                "protein_g": "not-a-number",  # raises ValueError inside loop -> skipped cleanly
                "carbs_g": 10.0,
            },
            {
                "name": "Olive Oil",
                "portion_g": 15.0,
                "protein_g": 0.0,
                "carbs_g": 0.0,
                "fat_g": 14.0,
                "confidence": 1.8,   # clamps to 1.0
                "category": "fat",
            },
        ]

        items, total_cal, tot_p, tot_c, tot_f, atwater_cal = apply_atwater_guardrails(raw_items)
        assert len(items) == 2
        assert items[0].name == "Food Item"
        assert items[0].category == "general"
        assert items[0].confidence == 0.1
        assert items[1].confidence == 1.0
        assert tot_p == 20.0
        assert tot_c == 10.0
        assert tot_f == 19.0
        # 20*4 + 10*4 + 19*9 = 80 + 40 + 171 = 291.0
        assert atwater_cal == 291.0
        assert total_cal == 291.0

    def test_apply_atwater_guardrails_empty_list(self):
        items, total_cal, tot_p, tot_c, tot_f, atwater_cal = apply_atwater_guardrails([])
        assert items == []
        assert (total_cal, tot_p, tot_c, tot_f, atwater_cal) == (0.0, 0.0, 0.0, 0.0, 0.0)

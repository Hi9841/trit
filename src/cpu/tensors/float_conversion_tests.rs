use super::{f16_to_f32, f32_to_f16};

mod rounding {
    use super::super::round_ties_even;

    #[test]
    fn no_remainder() {
        assert_eq!(round_ties_even(2, 0, 4), 2);
    }

    #[test]
    fn just_below_midpoint() {
        assert_eq!(round_ties_even(3, 3, 4), 3);
    }

    #[test]
    fn midpoint_after_even_bits() {
        assert_eq!(round_ties_even(2, 4, 4), 2);
    }

    #[test]
    fn midpoint_after_odd_bits() {
        assert_eq!(round_ties_even(3, 4, 4), 4);
    }

    #[test]
    fn just_above_midpoint() {
        assert_eq!(round_ties_even(2, 5, 4), 3);
    }

    #[test]
    fn carry_into_exponent() {
        assert_eq!(round_ties_even(0x03ff, 4, 4), 0x0400);
    }
}

mod narrowing {
    use super::f32_to_f16;

    #[test]
    fn positive_zero() {
        assert_eq!(f32_to_f16(f32::from_bits(0x0000_0000)), 0x0000);
    }

    #[test]
    fn negative_zero() {
        assert_eq!(f32_to_f16(f32::from_bits(0x8000_0000)), 0x8000);
    }

    #[test]
    fn one() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3f80_0000)), 0x3c00);
    }

    #[test]
    fn negative_two() {
        assert_eq!(f32_to_f16(f32::from_bits(0xc000_0000)), 0xc000);
    }

    #[test]
    fn smallest_f32_subnormal() {
        assert_eq!(f32_to_f16(f32::from_bits(0x0000_0001)), 0x0000);
    }

    #[test]
    fn negative_smallest_f32_subnormal() {
        assert_eq!(f32_to_f16(f32::from_bits(0x8000_0001)), 0x8000);
    }

    #[test]
    fn just_below_zero_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x32ff_ffff)), 0x0000);
    }

    #[test]
    fn zero_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3300_0000)), 0x0000);
    }

    #[test]
    fn just_above_zero_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3300_0001)), 0x0001);
    }

    #[test]
    fn smallest_f16_subnormal() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3380_0000)), 0x0001);
    }

    #[test]
    fn subnormal_midpoint_with_odd_lower_bits() {
        assert_eq!(f32_to_f16(f32::from_bits(0x33c0_0000)), 0x0002);
    }

    #[test]
    fn largest_f16_subnormal() {
        assert_eq!(f32_to_f16(f32::from_bits(0x387f_c000)), 0x03ff);
    }

    #[test]
    fn just_below_normal_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x387f_dfff)), 0x03ff);
    }

    #[test]
    fn normal_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x387f_e000)), 0x0400);
    }

    #[test]
    fn just_above_normal_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x387f_e001)), 0x0400);
    }

    #[test]
    fn smallest_f16_normal() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3880_0000)), 0x0400);
    }

    #[test]
    fn just_below_even_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3f80_0fff)), 0x3c00);
    }

    #[test]
    fn even_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3f80_1000)), 0x3c00);
    }

    #[test]
    fn just_above_even_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3f80_1001)), 0x3c01);
    }

    #[test]
    fn odd_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x3f80_3000)), 0x3c02);
    }

    #[test]
    fn largest_f16_finite() {
        assert_eq!(f32_to_f16(f32::from_bits(0x477f_e000)), 0x7bff);
    }

    #[test]
    fn just_below_overflow_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x477f_efff)), 0x7bff);
    }

    #[test]
    fn overflow_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x477f_f000)), 0x7c00);
    }

    #[test]
    fn just_above_overflow_midpoint() {
        assert_eq!(f32_to_f16(f32::from_bits(0x477f_f001)), 0x7c00);
    }

    #[test]
    fn largest_f32_finite() {
        assert_eq!(f32_to_f16(f32::from_bits(0x7f7f_ffff)), 0x7c00);
    }

    #[test]
    fn negative_largest_f32_finite() {
        assert_eq!(f32_to_f16(f32::from_bits(0xff7f_ffff)), 0xfc00);
    }

    #[test]
    fn positive_infinity() {
        assert_eq!(f32_to_f16(f32::from_bits(0x7f80_0000)), 0x7c00);
    }

    #[test]
    fn negative_infinity() {
        assert_eq!(f32_to_f16(f32::from_bits(0xff80_0000)), 0xfc00);
    }

    #[test]
    fn quiet_nan_with_payload() {
        assert_eq!(f32_to_f16(f32::from_bits(0x7fc1_2345)), 0x7e00);
    }

    #[test]
    fn signaling_nan() {
        assert_eq!(f32_to_f16(f32::from_bits(0x7f80_0001)), 0x7e00);
    }

    #[test]
    fn negative_nan() {
        assert_eq!(f32_to_f16(f32::from_bits(0xffc1_2345)), 0xfe00);
    }
}

mod widening {
    use super::f16_to_f32;

    #[test]
    fn positive_zero() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
    }

    #[test]
    fn negative_zero() {
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
    }

    #[test]
    fn one() {
        assert_eq!(f16_to_f32(0x3c00).to_bits(), 0x3f80_0000);
    }

    #[test]
    fn negative_two() {
        assert_eq!(f16_to_f32(0xc000).to_bits(), 0xc000_0000);
    }

    #[test]
    fn smallest_subnormal() {
        assert_eq!(f16_to_f32(0x0001).to_bits(), 0x3380_0000);
    }

    #[test]
    fn negative_smallest_subnormal() {
        assert_eq!(f16_to_f32(0x8001).to_bits(), 0xb380_0000);
    }

    #[test]
    fn largest_subnormal() {
        assert_eq!(f16_to_f32(0x03ff).to_bits(), 0x387f_c000);
    }

    #[test]
    fn smallest_normal() {
        assert_eq!(f16_to_f32(0x0400).to_bits(), 0x3880_0000);
    }

    #[test]
    fn largest_finite() {
        assert_eq!(f16_to_f32(0x7bff).to_bits(), 0x477f_e000);
    }

    #[test]
    fn positive_infinity() {
        assert_eq!(f16_to_f32(0x7c00).to_bits(), 0x7f80_0000);
    }

    #[test]
    fn negative_infinity() {
        assert_eq!(f16_to_f32(0xfc00).to_bits(), 0xff80_0000);
    }

    #[test]
    fn quiet_nan_with_payload() {
        assert_eq!(f16_to_f32(0x7e35).to_bits(), 0x7fc6_a000);
    }

    #[test]
    fn signaling_nan() {
        assert_eq!(f16_to_f32(0x7c01).to_bits(), 0x7f80_2000);
    }

    #[test]
    fn negative_nan() {
        assert_eq!(f16_to_f32(0xfe35).to_bits(), 0xffc6_a000);
    }
}

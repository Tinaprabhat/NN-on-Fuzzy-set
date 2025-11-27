import numpy as np
import skfuzzy as fuzz

class FuzzyLoadForecaster:
    def __init__(self):
        # Define universes
        self.load_range = np.arange(0, 1.01, 0.01)
        self.hour_range = np.arange(0, 24, 1)
        self.day_range = np.arange(0, 7, 1)
        self.month_range = np.arange(1, 13, 1)

        # Membership functions for Load (Input & Output)
        self.load_low = fuzz.trimf(self.load_range, [0, 0, 0.4])
        self.load_medium = fuzz.trimf(self.load_range, [0.2, 0.5, 0.8])
        self.load_high = fuzz.trimf(self.load_range, [0.6, 1, 1])

        # Membership functions for Hour
        self.hour_morning = fuzz.trimf(self.hour_range, [0, 6, 12])
        self.hour_afternoon = fuzz.trimf(self.hour_range, [10, 14, 18])
        self.hour_night = fuzz.trimf(self.hour_range, [16, 20, 23])

        # Membership functions for Day of Week
        self.weekday = fuzz.trapmf(self.day_range, [0, 0, 4, 4])
        self.weekend = fuzz.trapmf(self.day_range, [5, 5, 6, 6])

        # Membership for Month (season effect)
        self.summer = fuzz.trimf(self.month_range, [4, 6, 8])   # Apr–Aug
        self.winter = fuzz.trimf(self.month_range, [10, 12, 24]) # Oct–Feb
        self.neutral = fuzz.trimf(self.month_range, [2, 6, 10]) # Middle months

    def fuzzify(self, hour, day, month, load):
        """Return degree of membership for each fuzzy set."""

        return {
            "load_low": fuzz.interp_membership(self.load_range, self.load_low, load),
            "load_medium": fuzz.interp_membership(self.load_range, self.load_medium, load),
            "load_high": fuzz.interp_membership(self.load_range, self.load_high, load),

            "hour_morning": fuzz.interp_membership(self.hour_range, self.hour_morning, hour),
            "hour_afternoon": fuzz.interp_membership(self.hour_range, self.hour_afternoon, hour),
            "hour_night": fuzz.interp_membership(self.hour_range, self.hour_night, hour),

            "weekday": fuzz.interp_membership(self.day_range, self.weekday, day),
            "weekend": fuzz.interp_membership(self.day_range, self.weekend, day),

            "summer": fuzz.interp_membership(self.month_range, self.summer, month),
            "winter": fuzz.interp_membership(self.month_range, self.winter, month),
            "neutral": fuzz.interp_membership(self.month_range, self.neutral, month),
        }

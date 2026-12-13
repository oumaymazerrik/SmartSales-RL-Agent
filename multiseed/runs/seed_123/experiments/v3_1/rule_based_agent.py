class RuleBasedAgent:

    def select_action(self, state):

        engagement, interest, budget, readiness, fatigue, remaining_time = state

        if budget < 0.30:
            return 4

        if remaining_time <= 0.10 and readiness >= 0.65:
            return 2

        if fatigue >= 0.40:
            return 3

        if interest < 0.50:
            return 1

        if engagement < 0.50:
            return 0

        return 2

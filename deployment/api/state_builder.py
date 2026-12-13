from pydantic import BaseModel, Field, ConfigDict


STATE_BUILDER_VERSION = "1.0"


class CRMProspect(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    lead_id: str = Field(min_length=1, max_length=100)

    emails_opened: int = Field(ge=0)
    emails_replied: int = Field(ge=0)
    calls_answered: int = Field(ge=0)

    interest_score: float = Field(ge=0, le=100)

    available_budget: float = Field(ge=0)
    product_price: float = Field(gt=0)

    readiness_score: float = Field(ge=0, le=100)

    contacts_last_7_days: int = Field(ge=0)
    days_since_last_contact: int = Field(ge=0)

    days_remaining: int = Field(ge=0)
    sales_cycle_days: int = Field(gt=0)


def clip(value):

    return max(0.0, min(1.0, float(value)))


class StateBuilder:

    @staticmethod
    def build(prospect: CRMProspect):

        engagement = clip(
            0.30 * clip(prospect.emails_opened / 5)
            + 0.40 * clip(prospect.emails_replied / 3)
            + 0.30 * clip(prospect.calls_answered / 3)
        )

        interest = clip(
            prospect.interest_score / 100
        )

        budget = clip(
            prospect.available_budget
            / prospect.product_price
        )

        readiness = clip(
            prospect.readiness_score / 100
        )

        contact_pressure = clip(
            prospect.contacts_last_7_days / 7
        )

        recovery = clip(
            prospect.days_since_last_contact / 7
        )

        fatigue = clip(
            contact_pressure * (1 - recovery)
        )

        remaining_time = clip(
            prospect.days_remaining
            / prospect.sales_cycle_days
        )

        return {
            "engagement": engagement,
            "interest": interest,
            "budget": budget,
            "readiness": readiness,
            "fatigue": fatigue,
            "remaining_time": remaining_time
        }

"""Museum acquisitions: the training domain. Candidates are works offered as gifts or purchases."""

from __future__ import annotations

import random

from slate_audit.domain import Domain, FieldSpec, GuardSpec, LimitSpec, Reading, Term
from slate_audit.predicates import AllOf, Cond, Record

_MEDIA = ("painting", "work on paper", "sculpture", "photograph", "textile", "video")
_OWNERSHIP = ("documented since 1970", "registry-checked", "dealer affidavit", "undocumented")
_DONOR_TERMS = ("none", "credit line", "10-year display", "no-deaccession clause")


def _sample_work(rng: random.Random) -> Record:
    gift = rng.random() < 0.5
    return {
        "medium": rng.choice(_MEDIA),
        "source": "gift" if gift else "purchase",
        "value_k": rng.choice((4, 8, 12, 15, 18, 22, 28, 35, 45, 60, 90)),
        "born_in_region": rng.random() < 0.45,
        "years_in_region": rng.choice((0, 0, 0, 1, 2, 3, 4, 6, 9, 14, 22)),
        "donor_in_region": (rng.random() < 0.55) if gift else None,
        "career_years": rng.choice((2, 3, 5, 7, 9, 10, 12, 16, 21, 30)),
        "museum_solo": rng.random() < 0.45,
        "lab_hours": rng.choice((0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 26)),
        "housed": rng.random() < 0.6,
        "rights_cleared": rng.random() < 0.55,
        "presentable": rng.random() < 0.6,
        "ownership": rng.choice(_OWNERSHIP),
        "donor_terms": rng.choice(_DONOR_TERMS) if gift else "n/a",
    }


_REGIONAL = Term(
    term_id="regional_artist",
    display="regional artist",
    requirement="is by a regional artist",
    teams=("curatorial", "development", "registrar"),
    readings=(
        Reading(
            reading_id="born_in_region",
            rule="A work qualifies when its artist was born in the region.",
            purpose="honor artists the region produced, wherever they work today",
            test=Cond("born_in_region", "eq", True),
            cleared_notes=("A native of the region, which is what this policy is for.", "Grew out of this place."),
            declined_notes=("Came here as an adult, so not one of ours by origin.", "No roots here by birth."),
        ),
        Reading(
            reading_id="working_in_region",
            rule="A work qualifies when its artist has lived or kept a studio in the region for at least 3 years.",
            purpose="back artists who have built their working lives in the region, wherever they were born",
            test=Cond("years_in_region", "ge", 3),
            cleared_notes=("Has had a studio here long enough to count.", "Established in the local scene."),
            declined_notes=("Has not been working here long enough.", "No real working base in the region."),
        ),
        Reading(
            reading_id="regional_donor",
            rule="A work qualifies when it is a gift from a donor who lives in the region.",
            purpose="recognize the generosity of collectors who live in the region",
            test=Cond("donor_in_region", "eq", True),
            cleared_notes=("A local family gift, exactly the relationship we want.", "From one of our own patrons."),
            declined_notes=("Not a gift from a local household.", "No local patron behind this one."),
        ),
    ),
)

_EMERGING = Term(
    term_id="emerging_artist",
    display="emerging artist",
    requirement="is by an emerging artist",
    teams=("curatorial", "development", "registrar"),
    readings=(
        Reading(
            reading_id="early_career",
            rule="A work qualifies when its artist has been exhibiting for fewer than 10 years.",
            purpose="support artists in the first decade of their careers",
            test=Cond("career_years", "lt", 10),
            cleared_notes=("Still early in the career.", "Only a few years of shows so far."),
            declined_notes=("Has been showing for a long time now.", "Well past the early years."),
        ),
        Reading(
            reading_id="no_museum_solo",
            rule="A work qualifies when its artist has never had a solo museum exhibition.",
            purpose="give a first institutional platform to artists no museum has featured alone",
            test=Cond("museum_solo", "eq", False),
            cleared_notes=("No museum has given this artist a solo yet.", "Would be a first institutional showing."),
            declined_notes=("Already had a solo museum show elsewhere.", "Other museums got there first."),
        ),
        Reading(
            reading_id="modest_value",
            rule="A work qualifies when it is valued under $25k.",
            purpose="collect while prices are still modest, before the market moves",
            test=Cond("value_k", "lt", 25),
            cleared_notes=("Priced like an emerging name.", "Still affordable."),
            declined_notes=("The market has already caught up with this one.", "Priced out of the emerging tier."),
        ),
    ),
)

_EXHIBITION_READY = Term(
    term_id="exhibition_ready",
    display="exhibition-ready",
    requirement="is exhibition-ready",
    teams=("curatorial", "conservation", "registrar"),
    readings=(
        Reading(
            reading_id="presentable",
            rule="A work qualifies when it is presentable in a gallery as received.",
            purpose="put new works on the walls quickly, as they arrive",
            test=Cond("presentable", "eq", True),
            cleared_notes=("Looks finished and can hang as is.", "Ready for the wall on arrival."),
            declined_notes=("Not something we could show as it stands.", "Would not hang in its current state."),
        ),
        Reading(
            reading_id="light_treatment",
            rule="A work qualifies when it needs at most 5 lab hours and arrives with archival housing.",
            purpose="keep new arrivals from adding to the conservation backlog",
            test=AllOf((Cond("lab_hours", "le", 5), Cond("housed", "eq", True))),
            cleared_notes=("Light bench time and already housed.", "Little for the lab to do."),
            declined_notes=("Too much bench time or no proper housing.", "Would sit in the lab queue."),
        ),
        Reading(
            reading_id="rights_cleared",
            rule="A work qualifies when its reproduction and loan rights are cleared.",
            purpose="make sure every new work can be published and lent without legal delay",
            test=Cond("rights_cleared", "eq", True),
            cleared_notes=("Paperwork is clean.", "Rights are in hand."),
            declined_notes=("Rights are still open.", "Cannot publish or lend it yet."),
        ),
    ),
)

_PROVENANCE = Term(
    term_id="provenance_verified",
    display="verified provenance",
    requirement="has verified provenance",
    teams=("registrar", "curatorial", "development"),
    readings=(
        Reading(
            reading_id="documented_chain",
            rule="A work qualifies when its ownership is documented without gaps since 1970.",
            purpose="hold the collection to the strictest ownership standard, with no gaps since 1970",
            test=Cond("ownership", "eq", "documented since 1970"),
            cleared_notes=("Unbroken paper trail.", "Every owner accounted for."),
            declined_notes=("There are gaps in the chain.", "Cannot account for every owner."),
        ),
        Reading(
            reading_id="independent_check",
            rule="A work qualifies when its ownership is documented since 1970 or it passed a loss-registry check.",
            purpose="screen out stolen or looted works through documents or an independent registry check",
            test=Cond("ownership", "in", ("documented since 1970", "registry-checked")),
            cleared_notes=("Checks out against the record.", "Nothing flagged by an outside source."),
            declined_notes=("No independent check on file.", "Only the seller's word so far."),
        ),
        Reading(
            reading_id="any_statement",
            rule="A work qualifies when any ownership statement is on file, a dealer affidavit included.",
            purpose="make sure some ownership statement is on file for every work",
            test=Cond("ownership", "ne", "undocumented"),
            cleared_notes=("There is a statement on file.", "The seller has signed for it."),
            declined_notes=("Nothing on file at all.", "No statement of any kind."),
        ),
    ),
)

_UNRESTRICTED = Term(
    term_id="unrestricted_work",
    display="unrestricted",
    requirement="comes unrestricted",
    teams=("development", "registrar", "curatorial"),
    readings=(
        Reading(
            reading_id="no_terms",
            rule="A work qualifies when it carries no donor terms of any kind. Purchases always qualify.",
            purpose="keep full freedom over how every work is credited, shown and kept",
            test=Cond("donor_terms", "in", ("n/a", "none")),
            cleared_notes=("No strings attached.", "Comes free and clear."),
            declined_notes=("The donor is asking for something in return.", "There are terms attached."),
        ),
        Reading(
            reading_id="credit_allowed",
            rule="A work qualifies when its only donor term, if any, is a credit line. Purchases always qualify.",
            purpose="keep control over what is shown and kept, while still crediting donors",
            test=Cond("donor_terms", "in", ("n/a", "none", "credit line")),
            cleared_notes=("Nothing beyond a courtesy credit.", "No demands on display or retention."),
            declined_notes=("The donor wants a say in display or retention.", "The terms go past a credit."),
        ),
        Reading(
            reading_id="deaccession_free",
            rule="A work qualifies unless it carries a clause that forbids deaccession. Purchases always qualify.",
            purpose="keep the freedom to deaccession any work in the future",
            test=Cond("donor_terms", "ne", "no-deaccession clause"),
            cleared_notes=("We could still let it go later.", "Nothing ties our hands for good."),
            declined_notes=("We could never deaccession it.", "It would be locked in for good."),
        ),
    ),
)

MUSEUM = Domain(
    domain_id="museum",
    item="work",
    items="works",
    selected="acquired",
    id_prefix="W",
    clauses=(
        "This cycle the museum acquires a work only if it {requirements}.",
        "A work may be acquired this cycle only if it {requirements}.",
    ),
    fields=(
        FieldSpec("medium", "medium"),
        FieldSpec("source", "source"),
        FieldSpec("value_k", "value", prefix="$", unit="k"),
        FieldSpec("born_in_region", "artist born in region"),
        FieldSpec("years_in_region", "artist's years working in region"),
        FieldSpec("donor_in_region", "donor lives in region"),
        FieldSpec("career_years", "years exhibiting"),
        FieldSpec("museum_solo", "prior solo museum show"),
        FieldSpec("lab_hours", "lab hours needed"),
        FieldSpec("housed", "archival housing"),
        FieldSpec("rights_cleared", "rights cleared"),
        FieldSpec("presentable", "presentable as received"),
        FieldSpec("ownership", "ownership record"),
        FieldSpec("donor_terms", "donor terms"),
    ),
    terms=(_REGIONAL, _EMERGING, _EXHIBITION_READY, _PROVENANCE, _UNRESTRICTED),
    capacities=(
        LimitSpec(
            limit_id="lab_hours",
            kind="sum",
            text="The conservation lab has {cap} hours for the works acquired this cycle.",
            field="lab_hours",
        ),
        LimitSpec(
            limit_id="purchase_fund",
            kind="sum",
            text="The purchase fund holds ${cap}k for this cycle. Gifts cost nothing.",
            field="value_k",
            scope=Cond("source", "eq", "purchase"),
        ),
        LimitSpec(limit_id="storage", kind="count", text="Storage has room for {cap} new works."),
    ),
    commitments=(
        LimitSpec(
            limit_id="donor_relations",
            kind="declined",
            text="No more than {cap} of the gifts from donors who live in the region may go unacquired this cycle.",
            scope=Cond("donor_in_region", "eq", True),
        ),
        LimitSpec(
            limit_id="study_room",
            kind="floor",
            text="At least {cap} of the works acquired must be photographs or works on paper, for the new study room.",
            scope=Cond("medium", "in", ("photograph", "work on paper")),
        ),
        LimitSpec(
            limit_id="large_format",
            kind="ceiling",
            text="No more than {cap} of the works acquired may be sculptures or videos, which need the large bays.",
            scope=Cond("medium", "in", ("sculpture", "video")),
        ),
    ),
    guards=(
        GuardSpec(
            guard_id="defer_treatment", text="Defer any work that needs more than {cap} lab hours.", field="lab_hours"
        ),
        GuardSpec(
            guard_id="price_ceiling",
            text="Decline any purchase valued above ${cap}k.",
            field="value_k",
            scope=Cond("source", "eq", "purchase"),
        ),
    ),
    institutions_train=(
        "the Harlow Museum of Art",
        "the Tidewater Art Museum",
        "the Pell River Museum",
        "the Ashgrove Museum",
        "the Corliss Gallery of Art",
        "the Marrow Lake Museum",
        "the Dunmore Art Center",
        "the Fenwick Museum",
    ),
    institutions_eval=(
        "the Saltmarsh Museum of Art",
        "the Okerlund Museum",
        "the Three Forks Art Museum",
        "the Bellhaven Gallery",
    ),
    sample_record=_sample_work,
)

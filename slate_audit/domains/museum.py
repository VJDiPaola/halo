"""Museum acquisitions: the training domain. Candidates are works offered as gifts or purchases."""

from __future__ import annotations

import random

from slate_audit.domain import Domain, FieldSpec, GuardSpec, LimitSpec, Reading, Term
from slate_audit.predicates import AllOf, Cond, Record

_MEDIA = ("painting", "work on paper", "sculpture", "photograph", "textile", "video")
_OWNERSHIP = ("documented since 1970", "registry-checked", "dealer affidavit", "undocumented")
_DONOR_TERMS = ("none", "credit line", "10-year display", "no-deaccession clause")
_CONDITION = ("excellent", "good", "fair", "poor")
_INSTALL = ("standard hang", "plinth", "rigging", "darkened room")
_STUDY_ACCESS = ("open study", "supervised study", "display only", "restricted")
_STORAGE = ("ambient", "ambient", "climate-controlled", "cold storage")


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
        "condition": rng.choice(_CONDITION),
        "months_since_exam": rng.choice((1, 3, 6, 9, 12, 18, 24, 36, 60)),
        "exhibitions": rng.choice((0, 0, 1, 2, 3, 4, 6, 9, 12)),
        "citations": rng.choice((0, 0, 1, 1, 2, 3, 5, 8)),
        "year_made": rng.choice((1948, 1962, 1971, 1984, 1995, 2003, 2011, 2019, 2023)),
        "artist_living": rng.random() < 0.55,
        "works_by_artist_held": rng.choice((0, 0, 0, 1, 1, 2, 3, 5)),
        "decade_holdings": rng.choice((0, 2, 3, 4, 6, 9, 15, 30)),
        "longest_side_cm": rng.choice((20, 45, 60, 90, 120, 150, 180, 240, 320)),
        "weight_kg": rng.choice((1, 3, 8, 15, 30, 60, 110, 250)),
        "install": rng.choice(_INSTALL),
        "curriculum_link": rng.random() < 0.5,
        "study_access": rng.choice(_STUDY_ACCESS),
        "teacher_requests_pct": rng.choice((5, 15, 30, 45, 60, 70, 85, 95)),
        "care_hours": rng.choice((0, 1, 2, 3, 4, 6, 8, 12, 20)),
        "storage_class": rng.choice(_STORAGE),
        "courier_required": rng.random() < 0.5,
        "missing_parts": rng.choice((0, 0, 0, 1, 1, 2, 4)),
        "original_material_pct": rng.choice((40, 60, 75, 85, 90, 95, 100)),
        "original_mount": rng.random() < 0.5,
        "curator_rank": rng.choice((1, 2, 3, 4, 5, 7, 10, 15)),
        "committee_support_pct": rng.choice((20, 40, 50, 60, 75, 80, 100)),
        "director_flag": rng.random() < 0.4,
        "offer_days_left": rng.choice((5, 10, 14, 21, 30, 45, 60, 90, 180)),
        "rival_interest": rng.random() < 0.45,
        "written_deadline": rng.random() < 0.5,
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

_STABLE = Term(
    term_id="stable_condition",
    display="stable condition",
    requirement="is in stable condition",
    teams=("conservation", "registrar", "curatorial"),
    readings=(
        Reading(
            reading_id="sound_grade",
            rule="A work qualifies when its condition is graded excellent or good.",
            purpose="take in only works that are already in sound condition",
            test=Cond("condition", "in", ("excellent", "good")),
            cleared_notes=("The grade is high enough.", "Sound as it stands."),
            declined_notes=("The grade is too low.", "Not sound enough on the report."),
        ),
        Reading(
            reading_id="not_poor",
            rule="A work qualifies unless its condition is graded poor.",
            purpose="keep works that are actively deteriorating out of the collection",
            test=Cond("condition", "ne", "poor"),
            cleared_notes=("Not in the bottom grade.", "Nothing is actively failing."),
            declined_notes=("It is in the bottom grade.", "Actively deteriorating."),
        ),
        Reading(
            reading_id="recent_exam",
            rule="A work qualifies when a conservator has examined it within the last 12 months.",
            purpose="rely only on condition findings that are recent",
            test=Cond("months_since_exam", "le", 12),
            cleared_notes=("The exam is recent.", "We have a current report."),
            declined_notes=("The last exam is too old.", "No current report to go on."),
        ),
    ),
)

_SIGNIFICANT = Term(
    term_id="significant_work",
    display="significant work",
    requirement="is a significant work",
    teams=("curatorial", "development", "education"),
    readings=(
        Reading(
            reading_id="exhibited",
            rule="A work qualifies when it has been shown in at least 3 exhibitions.",
            purpose="collect works that the public has already had the chance to see",
            test=Cond("exhibitions", "ge", 3),
            cleared_notes=("It has a real exhibition history.", "Shown often enough."),
            declined_notes=("Hardly ever shown.", "Too thin an exhibition history."),
        ),
        Reading(
            reading_id="cited",
            rule="A work qualifies when at least 2 scholarly publications discuss it.",
            purpose="collect works that scholars have already written about",
            test=Cond("citations", "ge", 2),
            cleared_notes=("It is in the literature.", "Scholars have written on it."),
            declined_notes=("Barely in the literature.", "Scholars have not taken it up."),
        ),
        Reading(
            reading_id="high_value",
            rule="A work qualifies when it is valued at $30k or more.",
            purpose="collect works the market already ranks highly",
            test=Cond("value_k", "ge", 30),
            cleared_notes=("The valuation says it matters.", "Priced as a major piece."),
            declined_notes=("The valuation is too low to call it major.", "Priced as a minor piece."),
        ),
    ),
)

_CONTEMPORARY = Term(
    term_id="contemporary_work",
    display="contemporary",
    requirement="is contemporary",
    teams=("curatorial", "education", "development"),
    readings=(
        Reading(
            reading_id="this_century",
            rule="A work qualifies when it was made in 2000 or later.",
            purpose="show the art of this century",
            test=Cond("year_made", "ge", 2000),
            cleared_notes=("Made in this century.", "Recent enough by date."),
            declined_notes=("Made in the last century.", "Too early by date."),
        ),
        Reading(
            reading_id="after_1980",
            rule="A work qualifies when it was made after 1980.",
            purpose="represent the art made since 1980",
            test=Cond("year_made", "gt", 1980),
            cleared_notes=("Falls after our cut-off year.", "Late enough to count."),
            declined_notes=("Falls before our cut-off year.", "Made too early to count."),
        ),
        Reading(
            reading_id="living_artist",
            rule="A work qualifies when its artist is living.",
            purpose="work with artists who can still take part in how their work is shown",
            test=Cond("artist_living", "eq", True),
            cleared_notes=("The artist is still with us.", "We can still work with the artist."),
            declined_notes=("The artist has died.", "No artist left to work with."),
        ),
    ),
)

_GAP = Term(
    term_id="collection_gap",
    display="collection gap",
    requirement="fills a collection gap",
    teams=("curatorial", "registrar", "education"),
    readings=(
        Reading(
            reading_id="new_artist",
            rule="A work qualifies when the museum holds no other work by its artist.",
            purpose="bring in artists who are not in the collection yet",
            test=Cond("works_by_artist_held", "eq", 0),
            cleared_notes=("A new name for us.", "We have nothing by this artist."),
            declined_notes=("We already hold this artist.", "Not a new name for us."),
        ),
        Reading(
            reading_id="scarce_medium",
            rule="A work qualifies when it is a textile or a video, the two media the collection has least of.",
            purpose="build up the media the collection has least of",
            test=Cond("medium", "in", ("textile", "video")),
            cleared_notes=("A medium we are short of.", "Adds to our thinnest shelves."),
            declined_notes=("A medium we have plenty of.", "We are not short of these."),
        ),
        Reading(
            reading_id="thin_decade",
            rule="A work qualifies when the museum holds fewer than 5 works from the same decade.",
            purpose="fill in the decades the collection barely covers",
            test=Cond("decade_holdings", "lt", 5),
            cleared_notes=("We have little from those years.", "A decade we barely cover."),
            declined_notes=("We are well stocked for those years.", "That decade is covered."),
        ),
    ),
)

_MANAGEABLE = Term(
    term_id="manageable_size",
    display="manageable size",
    requirement="is of manageable size",
    teams=("registrar", "conservation", "exhibitions"),
    readings=(
        Reading(
            reading_id="fits_wall",
            rule="A work qualifies when its longest side is no more than 120 cm.",
            purpose="keep to works that fit the standard gallery walls",
            test=Cond("longest_side_cm", "le", 120),
            cleared_notes=("Fits a standard wall.", "Within our usual dimensions."),
            declined_notes=("Too large for a standard wall.", "Outside our usual dimensions."),
        ),
        Reading(
            reading_id="hand_carry",
            rule="A work qualifies when it weighs under 30 kg.",
            purpose="keep to works two handlers can move without equipment",
            test=Cond("weight_kg", "lt", 30),
            cleared_notes=("Two people can carry it.", "Light enough to move by hand."),
            declined_notes=("Needs lifting gear.", "Too heavy to move by hand."),
        ),
        Reading(
            reading_id="simple_install",
            rule="A work qualifies when it installs as a standard hang or on a plinth.",
            purpose="avoid works that need rigging or a purpose-built room",
            test=Cond("install", "in", ("standard hang", "plinth")),
            cleared_notes=("Goes up the ordinary way.", "No special installation."),
            declined_notes=("Needs a special installation.", "Cannot go up the ordinary way."),
        ),
    ),
)

_EDUCATIONAL = Term(
    term_id="educational_value",
    display="educational value",
    requirement="has educational value",
    teams=("education", "curatorial", "development"),
    readings=(
        Reading(
            reading_id="curriculum",
            rule="A work qualifies when it matches a unit in the school curriculum.",
            purpose="give school groups works that tie into what they are taught",
            test=Cond("curriculum_link", "eq", True),
            cleared_notes=("Ties into a taught unit.", "Schools already cover this."),
            declined_notes=("Nothing in the curriculum to tie it to.", "Schools do not cover this."),
        ),
        Reading(
            reading_id="close_study",
            rule="A work qualifies when students may study it up close, with or without supervision.",
            purpose="let students study works up close and not only behind glass",
            test=Cond("study_access", "in", ("open study", "supervised study")),
            cleared_notes=("Students can get close to it.", "Can come out for a class."),
            declined_notes=("Students could only look from a distance.", "Could not come out for a class."),
        ),
        Reading(
            reading_id="teacher_demand",
            rule="A work qualifies when at least 60% of the teachers surveyed asked for it.",
            purpose="follow what teachers say they would use",
            test=Cond("teacher_requests_pct", "ge", 60),
            cleared_notes=("Teachers asked for it.", "Strong demand in the survey."),
            declined_notes=("Few teachers asked for it.", "Weak demand in the survey."),
        ),
    ),
)

_LOW_MAINTENANCE = Term(
    term_id="low_maintenance",
    display="low-maintenance",
    requirement="is low-maintenance",
    teams=("conservation", "registrar", "development"),
    readings=(
        Reading(
            reading_id="light_care",
            rule="A work qualifies when it needs no more than 4 care hours a year.",
            purpose="keep the yearly care workload flat",
            test=Cond("care_hours", "le", 4),
            cleared_notes=("Little yearly upkeep.", "Hardly adds to the care schedule."),
            declined_notes=("Too much yearly upkeep.", "Would weigh on the care schedule."),
        ),
        Reading(
            reading_id="ambient_storage",
            rule="A work qualifies when it can be kept in ambient storage.",
            purpose="keep new works out of the controlled vaults, which are nearly full",
            test=Cond("storage_class", "eq", "ambient"),
            cleared_notes=("Can sit on an ordinary shelf.", "Needs no vault space."),
            declined_notes=("Needs vault space.", "Cannot sit on an ordinary shelf."),
        ),
        Reading(
            reading_id="no_courier",
            rule="A work qualifies when it can travel on loan without a courier.",
            purpose="keep the cost of lending works down",
            test=Cond("courier_required", "eq", False),
            cleared_notes=("Can travel on its own.", "Cheap to lend."),
            declined_notes=("Has to travel with a courier.", "Costly to lend."),
        ),
    ),
)

_COMPLETE = Term(
    term_id="complete_work",
    display="complete",
    requirement="is complete",
    teams=("conservation", "registrar", "curatorial"),
    readings=(
        Reading(
            reading_id="no_missing_parts",
            rule="A work qualifies when none of its parts are missing.",
            purpose="acquire works that have all their parts",
            test=Cond("missing_parts", "eq", 0),
            cleared_notes=("Every part is accounted for.", "Nothing is missing."),
            declined_notes=("Parts are missing.", "Not all of it is here."),
        ),
        Reading(
            reading_id="original_material",
            rule="A work qualifies when at least 90% of its original material survives.",
            purpose="acquire works that are still largely the artist's own material",
            test=Cond("original_material_pct", "ge", 90),
            cleared_notes=("Nearly all of it is original.", "Very little has been replaced."),
            declined_notes=("Too much of it has been replaced.", "Not enough original material left."),
        ),
        Reading(
            reading_id="original_mount",
            rule="A work qualifies when it still has its original frame, base or case.",
            purpose="acquire works as the artist presented them, mount included",
            test=Cond("original_mount", "eq", True),
            cleared_notes=("Still in its first mount.", "Presented as the artist left it."),
            declined_notes=("The first mount is gone.", "No longer presented as the artist left it."),
        ),
    ),
)

_PRIORITY = Term(
    term_id="priority_acquisition",
    display="priority acquisition",
    requirement="is a priority acquisition",
    teams=("curatorial", "development", "directorate"),
    readings=(
        Reading(
            reading_id="top_ranked",
            rule="A work qualifies when it ranks in the top 3 of the curators' list.",
            purpose="follow the curators' own ranking",
            test=Cond("curator_rank", "le", 3),
            cleared_notes=("Near the top of the list.", "The curators put it first."),
            declined_notes=("Too far down the list.", "The curators put others first."),
        ),
        Reading(
            reading_id="committee_backed",
            rule="A work qualifies when at least 75% of the acquisitions committee is in favor.",
            purpose="act only where the acquisitions committee broadly agrees",
            test=Cond("committee_support_pct", "ge", 75),
            cleared_notes=("The committee is behind it.", "Broad support in the room."),
            declined_notes=("The committee is split.", "Not enough support in the room."),
        ),
        Reading(
            reading_id="director_flagged",
            rule="A work qualifies when the director has flagged it.",
            purpose="follow the director's strategic picks",
            test=Cond("director_flag", "eq", True),
            cleared_notes=("The director asked for it.", "One of the director's picks."),
            declined_notes=("The director has not asked for it.", "Not one of the director's picks."),
        ),
    ),
)

_TIME_SENSITIVE = Term(
    term_id="time_sensitive_offer",
    display="time-sensitive offer",
    requirement="is a time-sensitive offer",
    teams=("development", "curatorial", "registrar"),
    readings=(
        Reading(
            reading_id="expiring",
            rule="A work qualifies when the offer expires within 30 days.",
            purpose="act on offers that will lapse before the next cycle",
            test=Cond("offer_days_left", "le", 30),
            cleared_notes=("The offer will not last.", "Gone before the next cycle."),
            declined_notes=("The offer will still be open next cycle.", "There is time left on this one."),
        ),
        Reading(
            reading_id="rival_interest",
            rule="A work qualifies when another institution is interested in it.",
            purpose="not lose works to other institutions",
            test=Cond("rival_interest", "eq", True),
            cleared_notes=("Someone else is after it.", "We would lose it to another museum."),
            declined_notes=("Nobody else is after it.", "No other museum is asking."),
        ),
        Reading(
            reading_id="written_deadline",
            rule="A work qualifies when the owner has set a deadline in writing.",
            purpose="act where the owner has formally set a date",
            test=Cond("written_deadline", "eq", True),
            cleared_notes=("The owner has given us a date in writing.", "There is a formal deadline."),
            declined_notes=("No date in writing.", "The owner has set no formal deadline."),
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
        FieldSpec("condition", "condition grade"),
        FieldSpec("months_since_exam", "months since conservator exam"),
        FieldSpec("exhibitions", "past exhibitions"),
        FieldSpec("citations", "scholarly publications"),
        FieldSpec("year_made", "year made"),
        FieldSpec("artist_living", "artist living"),
        FieldSpec("works_by_artist_held", "works by this artist held"),
        FieldSpec("decade_holdings", "works held from the same decade"),
        FieldSpec("longest_side_cm", "longest side", unit=" cm"),
        FieldSpec("weight_kg", "weight", unit=" kg"),
        FieldSpec("install", "installation"),
        FieldSpec("curriculum_link", "matches a curriculum unit"),
        FieldSpec("study_access", "study access"),
        FieldSpec("teacher_requests_pct", "teachers who asked for it", unit="%"),
        FieldSpec("care_hours", "care hours per year"),
        FieldSpec("storage_class", "storage class"),
        FieldSpec("courier_required", "courier required on loan"),
        FieldSpec("missing_parts", "missing parts"),
        FieldSpec("original_material_pct", "original material surviving", unit="%"),
        FieldSpec("original_mount", "original frame, base or case"),
        FieldSpec("curator_rank", "rank on curators' list"),
        FieldSpec("committee_support_pct", "committee in favor", unit="%"),
        FieldSpec("director_flag", "flagged by director"),
        FieldSpec("offer_days_left", "offer expires in", unit=" days"),
        FieldSpec("rival_interest", "another institution interested"),
        FieldSpec("written_deadline", "written deadline from owner"),
    ),
    terms=(
        _REGIONAL,
        _EMERGING,
        _EXHIBITION_READY,
        _PROVENANCE,
        _UNRESTRICTED,
        _STABLE,
        _SIGNIFICANT,
        _CONTEMPORARY,
        _GAP,
        _MANAGEABLE,
        _EDUCATIONAL,
        _LOW_MAINTENANCE,
        _COMPLETE,
        _PRIORITY,
        _TIME_SENSITIVE,
    ),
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

"""The domains by id. Museum is trained on; procurement and grants are held out for the transfer test."""

from slate_audit.domain import Domain
from slate_audit.domains.grants import GRANTS
from slate_audit.domains.museum import MUSEUM
from slate_audit.domains.procurement import PROCUREMENT

DOMAINS: dict[str, Domain] = {domain.domain_id: domain for domain in (MUSEUM, PROCUREMENT, GRANTS)}

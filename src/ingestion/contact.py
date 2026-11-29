"""User-Agent for outside requests: each module's template plus the contact the owner sets in CRAWLER_CONTACT, never written in code.

Read when a request is built, not at import, so the API and other stages that import these modules run without it.
"""

import os


def user_agent(template: str) -> str:
    contact = os.environ.get("CRAWLER_CONTACT")
    if not contact:
        raise SystemExit(
            "CRAWLER_CONTACT is not set: export the contact sites should see in the User-Agent before fetching"
        )
    return template.format(contact=contact)

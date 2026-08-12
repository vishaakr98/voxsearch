"""Fixtures borrowed from the API tests.

`services` and `client` wire a container to temporary storage with one pre-ingested recording, which
is exactly the setup a whole-pipeline golden needs. Re-exported rather than rebuilt so there is
one description of a running VoxSearch in the suite; a second copy would drift and the goldens
would then be pinning the copy rather than the app.
"""

from tests.test_api.test_routes import client, services  # noqa: F401

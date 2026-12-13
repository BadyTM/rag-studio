from ragstudio import __version__


class TestToken:
    def test_api_refuses_requests_without_the_token(self, anonymous):
        response = anonymous.get("/api/health")
        assert response.status_code == 401
        assert response.json() == {"code": "unauthorized", "params": {}}

    def test_api_refuses_a_wrong_token(self, anonymous):
        assert anonymous.get("/api/health", headers={"X-RagStudio-Token": "guess"}).status_code == 401

    def test_static_ui_needs_no_token(self, anonymous):
        page = anonymous.get("/")
        assert page.status_code == 200
        assert '<div id="root">' in page.text
        assert anonymous.get("/i18n/cs.json").json()["nav.library"] == "Knihovna"

    def test_static_files_are_not_cached(self, anonymous):
        assert anonymous.get("/js/app.js").headers["cache-control"] == "no-store"


class TestHealth:
    def test_reports_version_and_home(self, client, home):
        body = client.get("/api/health").json()
        assert body == {"status": "ok", "version": __version__, "home": str(home)}


class TestUsageTotals:
    def test_sums_what_was_logged_since(self, client, repo):
        repo.log_usage(provider="anthropic", backend="api", model="claude-haiku-5-5", purpose="answer",
                       cost_usd=0.25, api_equiv_usd=0.25)
        repo.log_usage(provider="anthropic", backend="cli", model="claude-sonnet-5-5", purpose="answer",
                       api_equiv_usd=0.5)
        # The status bar sends its local midnight as toISOString() does, Z and milliseconds.
        today = client.get("/api/usage/totals", params={"since": "2000-01-01T00:00:00.000Z"}).json()
        assert today["calls"] == 2 and today["since"] == "2000-01-01T00:00:00+00:00"
        assert today["cost_usd"] == 0.25 and today["api_equiv_usd"] == 0.75
        later = client.get("/api/usage/totals", params={"since": "2999-01-01T00:00:00+01:00"}).json()
        assert later["calls"] == 0 and later["cost_usd"] == 0

    def test_since_needs_a_time_zone(self, client):
        assert client.get("/api/usage/totals", params={"since": "2026-11-19T00:00:00"}).status_code == 422
        assert client.get("/api/usage/totals", params={"since": "yesterday"}).status_code == 422


class TestSettingsApi:
    def test_get_returns_defaults(self, client):
        assert client.get("/api/settings").json()["ui.zoom"] == 100

    def test_put_stores_the_value(self, client):
        assert client.put("/api/settings/ui.language", json={"value": "cs"}).status_code == 200
        assert client.get("/api/settings").json()["ui.language"] == "cs"

    def test_invalid_value_returns_a_code(self, client):
        response = client.put("/api/settings/ui.zoom", json={"value": 42})
        assert response.status_code == 422
        assert response.json() == {"code": "invalid_setting", "params": {"key": "ui.zoom"}}

    def test_unknown_key_returns_a_code(self, client):
        response = client.put("/api/settings/nope", json={"value": 1})
        assert response.status_code == 404
        assert response.json()["code"] == "unknown_setting"

    def test_malformed_body_returns_a_code(self, client):
        response = client.put("/api/settings/ui.zoom", json={"wrong": 1})
        assert response.status_code == 422
        assert response.json()["code"] == "bad_request"

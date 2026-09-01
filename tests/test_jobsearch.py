"""Student-side job search: CV + query -> ranked offers."""

from fastapi.testclient import TestClient

from app.main import app
from app.jobsearch import title_relevance

client = TestClient(app)

CV = {"education": ["OFPPT: ISTA"], "skills": ["Python", "TensorFlow", "Docker"],
      "projects": ["image classifier"], "experience": []}
OFFERS = [
    {"id": 1, "title": "AI/ML Engineering Intern",
     "required_skills": ["Python", "TensorFlow", "Docker", "PyTorch"]},
    {"id": 2, "title": "Backend Engineering Intern",
     "required_skills": ["Python", "FastAPI", "PostgreSQL"]},
    {"id": 3, "title": "Security Analyst Intern",
     "required_skills": ["Linux", "Networking", "Nmap"]},
]


def search(**kw):
    payload = {"cv": CV, "internships": OFFERS, **kw}
    r = client.post("/ai/jobs/search", json=payload)
    assert r.status_code == 200, r.text
    return r.json()


# --- title relevance ---

def test_stemming_matches_engineer_to_engineering():
    assert title_relevance("AI engineer", "AI/ML Engineering Intern") == 1.0


def test_unrelated_query_scores_zero():
    assert title_relevance("backend", "Security Analyst Intern") == 0.0


def test_noise_words_alone_still_match_rather_than_returning_nothing():
    """'internship' is noise, but the student still meant something."""
    assert title_relevance("internship", "Backend Engineering Intern") > 0


def test_empty_query_matches_everything():
    assert title_relevance("", "Anything At All") == 1.0


# --- filtering ---

def test_query_filters_out_irrelevant_offers():
    d = search(query="AI engineer")
    titles = [r["title"] for r in d["results"]]
    assert "Security Analyst Intern" not in titles
    assert d["matched_query"] < d["total_offers"]


def test_empty_query_browses_everything_ranked_by_fit():
    d = search(query="")
    assert d["returned"] == 3
    scores = [r["fit_score"] for r in d["results"]]
    assert scores == sorted(scores, reverse=True)


def test_min_fit_filters_after_the_title_filter():
    d = search(query="", min_fit=60)
    assert all(r["fit_score"] >= 60 for r in d["results"])
    assert d["matched_query"] == 3          # all passed the title filter
    assert d["returned"] < 3                # but not the fit threshold


def test_counts_explain_where_offers_were_dropped():
    """total >= matched_query >= returned, so the UI can say why."""
    d = search(query="AI engineer", min_fit=60)
    assert d["total_offers"] >= d["matched_query"] >= d["returned"]


# --- ranking ---

def test_best_fitting_relevant_job_ranks_first():
    d = search(query="engineering")
    assert d["results"][0]["internship_id"] == 1     # 3 of 4 skills
    assert d["results"][0]["fit_score"] == 75


def test_relevance_filters_but_fit_ranks():
    """
    A high-relevance/low-fit job must not outrank a lower-relevance
    job that fits better — filter then rank, not a blend.
    """
    d = search(query="engineering", min_relevance=0.1)
    ids = [r["internship_id"] for r in d["results"]]
    assert ids[0] == 1
    assert d["results"][0]["fit_score"] > d["results"][-1]["fit_score"]


def test_results_are_deterministic():
    a, b = search(query="AI engineer"), search(query="AI engineer")
    assert [r["internship_id"] for r in a["results"]] == \
           [r["internship_id"] for r in b["results"]]
    assert [r["fit_score"] for r in a["results"]] == [r["fit_score"] for r in b["results"]]


def test_search_never_calls_the_model(monkeypatch):
    """Deterministic by design — a search box must not depend on an LLM."""
    async def explode(prompt, mock_response):
        raise AssertionError("job search must not call the model")
    monkeypatch.setattr("app.main.generate_json", explode)
    assert search(query="AI engineer")["returned"] >= 1


def test_coverage_is_reported_so_the_ui_can_explain_the_score():
    d = search(query="AI engineer")
    top = d["results"][0]
    assert top["coverage"]["matched_count"] == 3
    assert top["coverage"]["required_count"] == 4
    assert "pytorch" in top["coverage"]["missing_skills"]


def test_limit_caps_results():
    assert search(query="", limit=1)["returned"] == 1


def test_oversized_offer_list_is_rejected():
    from app.config import settings
    many = [{"id": i, "title": "t", "required_skills": []}
            for i in range(settings.MAX_INTERNSHIPS + 1)]
    r = client.post("/ai/jobs/search", json={"cv": CV, "internships": many})
    assert r.status_code == 422


# --- ui ---

def test_search_bench_is_served_and_linked():
    r = client.get("/ui/search")
    assert r.status_code == 200 and "job search" in r.text
    assert "/ai/jobs/search" in r.text
    for other in ("/ui/company",):
        assert other in r.text


def test_all_three_benches_cross_link():
    for path in ("/ui", "/ui/search", "/ui/company"):
        html = client.get(path).text
        assert "/ui/search" in html and "/ui/company" in html
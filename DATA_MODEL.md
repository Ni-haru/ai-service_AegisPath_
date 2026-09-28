# Data model — the AI service's contract with the database

**Who this is for:** whoever owns the database and the backend. It describes
what the AI service needs to read, why each field exists, and what happens when
a field is absent. No Python.

**The short version:** nothing here is required. The AI service already works on
what exists today — a student's skills and an internship's `required_skills`.
Every field below adds one signal. Ship them in any order; each one that lands
makes recommendations better and RAG answerable, and none of them break
anything by being missing.

---

## 1. The one rule that matters

**A field that is absent must be absent, not empty-stringed or zeroed.**

The AI service drops a scoring signal when either side has no data for it, and
renormalises the rest. That is what stops a student who filled in more fields
from ranking below one who filled in fewer. `NULL` and `[]` mean "not stated"
and behave correctly. `""`, `0` and `"unknown"` are values, and they will be
scored as values.

---

## 2. Tables

### `companies` — new

Internships currently have no owner, which makes *"which companies work with
Python?"* unanswerable. `POST /ai/rag/ask` can already answer that shape of
question from documents passed in the request — what is missing is the company
record to pass.

| Column | Type | Notes |
|---|---|---|
| `id` | `bigserial` PK | |
| `name` | `varchar(200)` NOT NULL | |
| `description` | `text` | Free prose. Feeds RAG, not scoring |
| `industry` | `varchar(120)` | |
| `location` | `varchar(120)` | City |
| `size` | enum | `1-10`, `11-50`, `50-200`, `200-1000`, `1000+` |
| `technologies` | `text[]` or join table | Feeds RAG and company search |
| `values` | `text[]` | RAG only |
| `website` | `varchar(300)` | |

### `internships` — extended

Everything above the line exists today and must not change.

| Column | Type | Feeds | Notes |
|---|---|---|---|
| `id` | `bigserial` PK | all | |
| `title` | `varchar(300)` | search relevance | |
| `required_skills` | `text[]` / join | **scoring, weight 0.50** | The dominant signal |
| — | | | |
| `company_id` | FK → `companies` | RAG | |
| `description` | `text` | RAG | |
| `preferred_skills` | `text[]` / join | scoring, 0.15 | Nice-to-haves. Separating these from required is what lets two identical-requirement offers be ranked apart |
| `responsibilities` | `text[]` | RAG | |
| `education` | `text[]` | scoring, 0.10 | Fields of study, e.g. `Computer Science`. Matched as a substring against the student's education text |
| `languages` | `text[]` | scoring, 0.05 | |
| `experience_level` | enum | scoring, 0.10 | `student`/`intern`/`junior`/`mid`/`senior`. Ordered — one level above the candidate is a stretch, not a rejection |
| `employment_type` | enum | filter | `internship`/`apprenticeship`/`part-time`/`full-time` |
| `location` | `varchar(120)` | scoring, 0.10 | City |
| `remote` | `boolean` | scoring | When true, location stops being a scoring signal at all — it is identical for every candidate, so it separates nobody |
| `duration_months` | `smallint` | filter | |
| `paid` | `boolean` | filter | **Boolean, not an amount.** A stipend figure invites a ranking signal, and ranking students by what they will be paid is not a feature anyone asked for |

### `students` / `profiles` — extended

| Column | Type | Feeds | Notes |
|---|---|---|---|
| `id` | PK | | |
| `skills` | `text[]` / join | **scoring, 0.50** | |
| `education` | see below | scoring | |
| `projects` | see below | CV scoring, evidence | |
| `experience` | see below | CV scoring, evidence | |
| `languages` | `text[]` | scoring, 0.05 | |
| `certifications` | `text[]` | RAG | |
| `interests` | `text[]` | RAG | |
| `preferred_locations` | `text[]` | scoring, 0.10 | |
| `experience_level` | enum | scoring, 0.10 | Same vocabulary as internships |
| `open_to_remote` | `boolean` | filter | |

### Structured sub-entities

Currently the service receives education, projects and experience as arrays of
strings, and that keeps working. Structured tables are better for the frontend
and for RAG, and the AI service flattens them back to text when it scores.

```
student_education   (id, student_id, degree, institution, field, start_year, end_year)
student_projects    (id, student_id, name, description, technologies[], url)
student_experience  (id, student_id, title, company, description, technologies[])
```

`description` matters more than it looks. CV scoring rewards **evidence** —
digits and outcome verbs in project and experience text. *"Built a chat app"*
and *"chat app handling 500 concurrent users"* score differently, and that
difference comes entirely from this column. If the UI caps it at 100 characters,
the signal disappears.

---

## 3. Skills: normalise them, or the matching quietly degrades

Skill matching is exact after lowercasing and whitespace collapsing. So
`Python`, `python ` and `PYTHON` all match, but these do not:

```
Node.js  /  NodeJS  /  Node
PostgreSQL  /  Postgres  /  psql
scikit-learn  /  sklearn
```

Free-text skill entry produces all of these within a week. Two options, in
order of preference:

1. **A `skills` table with an alias column**, and free text resolved to a
   canonical id on write. Best answer, and it makes `skills[]` a join table
   rather than an array.
2. **A frontend autocomplete backed by a fixed list**, with free text allowed
   but flagged for review.

Whichever you pick, the AI service wants the canonical string. It should not be
guessing that `sklearn` and `scikit-learn` are the same thing — if it starts
doing that it will eventually decide `Java` and `JavaScript` are too.

---

## 4. What the AI service does NOT want stored

Not an oversight — each of these was considered and rejected:

- **Age, date of birth, photo, gender, nationality, marital status.** None feed
  scoring, retrieval or a filter. Most would be a discrimination problem: a
  recommender that can see them is a recommender that can be shown to
  discriminate on them, and "we never used that column" is not a defence when
  the column was in the input.
- **Stipend amount.** See `paid` above.
- **Any free-text field intended to be shown to the model and also trusted.**
  Everything from these tables reaches a prompt. The AI service treats all of it
  as untrusted data, which is why scores are computed in Python — but the
  backend should not add a field whose *purpose* is to instruct.

---

## 5. What the AI service needs at request time

It does not query the database. The backend passes what it has, per request:

| Endpoint | Needs |
|---|---|
| `POST /ai/cv/analyze` | one CV |
| `POST /ai/recommend`, `/ai/recommend/detailed` | one student + the candidate internships |
| `POST /ai/rank/students` | one internship + the candidate students |
| `POST /ai/jobs/search` | one CV + a query + the offers to search |
| `POST /ai/moderate` | one piece of content + which surface it came from |

Caps enforced today: 100 internships and 500 students per request, 20k
characters per CV, 5k per moderated message. Paginate above those rather than
raising them — every field ends up inside a prompt, and an unbounded prompt is a
request any caller can make expensive.

Once RAG lands, the AI service will want **read access to a `rag_documents`
table** with a vector column (`pgvector`), populated from the rows above. That
is the next conversation, not this one.

---

## 6. What I need from you

1. Confirm the enum vocabularies (`experience_level`, `employment_type`,
   company `size`) or send back the ones you prefer — I will match whatever you
   pick, but they need to be closed sets, not free text.
2. Decide on skill normalisation, option 1 or 2 above.
3. Tell me the JSON field names you will actually send. I will match your
   spelling; I only need them fixed before the frontend starts calling.

Nothing in the AI service blocks on any of this. It all works today on the
fields that already exist, and each one you add turns on one more signal.
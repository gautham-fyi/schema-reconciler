from conftest import ROOT

from schema_reconciler.apply import apply_plan
from schema_reconciler.config import Settings
from schema_reconciler.reconcile import build_plan
from schema_reconciler.schema import MappingPlan
from schema_reconciler.sources import load_source

CRM = str(ROOT / "examples" / "crm_export.csv")
SHOP = str(ROOT / "examples" / "shop_users.json")


def by_col(plan):
    return {m.source_column: m for m in plan.columns}


def test_rules_only_maps_obvious_columns(schema, tmp_path):
    df = load_source(CRM)
    plan = build_plan(df, schema, Settings(cache_dir=tmp_path), None, "crm")
    m = by_col(plan)
    assert m["E-Mail Address"].target_field == "email" and m["E-Mail Address"].method == "rules"
    assert m["Name"].target_field == "full_name"
    assert m["Joined"].target_field == "signup_date"
    # 03/14/2023 says month-first, 25/12/2022 says day-first: tie -> default, and flagged
    assert m["Joined"].params["dayfirst"] is False
    assert any("mixed" in w for w in m["Joined"].warnings)
    # nothing is guessed without the LLM
    assert all(x.method in {"rules", "needs_review", "unmapped"} for x in plan.columns)


def test_llm_only_sees_allowed_targets_and_is_validated(schema, tmp_path, fake_llm_cls):
    df = load_source(SHOP)
    llm = fake_llm_cls(
        columns={
            "id": "customer_id",
            "first_seen": "signup_date",
            "total_spent": "lifetime_value",
            "state": "status",
            "optin": "marketing_opt_in",
            "mobile": "phone",
            "profile.displayName": "full_name",
            "profile.mail": "email",
        },
        labels={"Suspended": "churned"},
    )
    plan = build_plan(df, schema, Settings(cache_dir=tmp_path), llm, "shop")
    m = by_col(plan)
    assert m["first_seen"].target_field == "signup_date"
    assert m["first_seen"].params["dayfirst"] is True
    assert m["total_spent"].params["decimal"] == ","
    assert m["state"].value_map == {"Closed": "churned", "Live": "active", "Suspended": "churned", "Trialing": "trial"}
    # every LLM request is a closed choice
    for name, body, js in llm.requests:
        if name == "column_mapping":
            for c in body["source_columns"]:
                assert js["properties"][c["key"]]["properties"]["target"]["enum"] == c["allowed_targets"]
    assert plan.unmapped_fields == []


def test_invalid_llm_answer_is_not_trusted(schema, tmp_path, fake_llm_cls):
    df = load_source(SHOP)
    llm = fake_llm_cls(columns={"first_seen": "made_up_field"})
    plan = build_plan(df, schema, Settings(cache_dir=tmp_path), llm, "shop")
    m = by_col(plan)["first_seen"]
    assert m.target_field is None and m.method == "needs_review"


def test_conflicting_llm_answers_resolve_one_to_one(schema, tmp_path, fake_llm_cls):
    df = load_source(CRM)
    llm = fake_llm_cls(columns={"Cust #": "customer_id", "notes_internal": "customer_id"})
    plan = build_plan(df, schema, Settings(cache_dir=tmp_path), llm, "crm")
    targets = [m.target_field for m in plan.columns if m.target_field]
    assert len(targets) == len(set(targets))


def test_end_to_end_apply_is_deterministic(schema, tmp_path, fake_llm_cls):
    df = load_source(CRM)
    llm = fake_llm_cls(
        columns={
            "Cust #": "customer_id",
            "Tel.": "phone",
            "LTV ($)": "lifetime_value",
            "Acct Status": "status",
            "Newsletter?": "marketing_opt_in",
        },
        labels={"Paying": "active", "Gone": "churned"},
    )
    plan = build_plan(df, schema, Settings(cache_dir=tmp_path), llm, "crm")
    path = tmp_path / "plan.yaml"
    plan.save(path)
    reloaded = MappingPlan.load(path)
    a = apply_plan(df, reloaded, schema, "crm")
    b = apply_plan(df, reloaded, schema, "crm")
    assert a.data.equals(b.data)
    row0 = a.data.iloc[0]
    assert row0["email"] == "alice@example.com"
    assert row0["phone"] == "+15551234567"
    assert row0["lifetime_value"] == 1204.5
    assert row0["status"] == "active"
    assert row0["marketing_opt_in"] is True
    errors = set(zip(a.rejects["target_field"], a.rejects["error"], strict=True))
    assert ("email", "invalid email") in errors
    assert ("customer_id", "required field is empty") in errors

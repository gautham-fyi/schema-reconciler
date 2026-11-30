"""Seeded generator of messy sources with exact ground truth.

Each source is a table drawn from one of three canonical schemas. For every column we know
the true canonical field (or "__unmapped__" for distractors), and for every categorical label
we know the true canonical value (or None when it means unknown). Column names come from three
difficulty tiers:

  easy    the field name or a declared alias (rules should solve these)
  medium  abbreviations, camelCase, near-synonyms
  hard    other languages, opaque or generic names: only the values give it away

Value formats (date order, decimal comma, phone style, boolean tokens) vary per column.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..resolvers import UNMAPPED
from ..schema import CanonicalSchema

TIERS = ("easy", "medium", "hard")

# --------------------------------------------------------------------------- canonical schemas

SCHEMAS: dict[str, dict] = {
    "customer": {
        "entity": "customer",
        "description": "A person or business that has an account with us.",
        "fields": [
            {
                "name": "customer_id",
                "type": "string",
                "required": True,
                "description": "Stable identifier of the customer in the source system.",
                "aliases": ["cust id", "client id", "customer number"],
            },
            {
                "name": "email",
                "type": "email",
                "description": "Primary contact email address.",
                "aliases": ["email address"],
            },
            {
                "name": "full_name",
                "type": "string",
                "description": "Customer's full display name.",
                "aliases": ["name", "customer name"],
            },
            {
                "name": "phone",
                "type": "phone",
                "description": "Primary phone number.",
                "aliases": ["phone number", "telephone"],
                "params": {"default_country_code": "1"},
            },
            {
                "name": "signup_date",
                "type": "date",
                "description": "Date the customer first registered.",
                "aliases": ["joined", "created at"],
            },
            {
                "name": "lifetime_value",
                "type": "number",
                "description": "Total revenue from this customer in the source currency.",
                "aliases": ["ltv", "total spent"],
            },
            {
                "name": "status",
                "type": "enum",
                "description": "Lifecycle status of the account.",
                "aliases": ["account status"],
                "values": ["active", "trial", "churned"],
                "value_aliases": {"active": ["live"], "trial": ["trialing"], "churned": ["cancelled", "canceled"]},
            },
            {
                "name": "marketing_opt_in",
                "type": "boolean",
                "description": "Whether the customer agreed to receive marketing messages.",
                "aliases": ["newsletter", "subscribed"],
            },
        ],
    },
    "order": {
        "entity": "order",
        "description": "A purchase placed by a customer.",
        "fields": [
            {
                "name": "order_id",
                "type": "string",
                "required": True,
                "description": "Unique identifier of the order.",
                "aliases": ["order number"],
            },
            {
                "name": "customer_ref",
                "type": "string",
                "description": "Identifier of the customer who placed the order.",
                "aliases": ["customer id"],
            },
            {
                "name": "order_date",
                "type": "date",
                "description": "Date the order was placed.",
                "aliases": ["ordered at", "purchase date"],
            },
            {
                "name": "total_amount",
                "type": "number",
                "description": "Order total including tax.",
                "aliases": ["total", "order total"],
            },
            {
                "name": "currency",
                "type": "enum",
                "description": "ISO currency of the order total.",
                "values": ["USD", "EUR", "GBP", "INR"],
                "value_aliases": {"USD": ["$"], "EUR": ["€"], "GBP": ["£"]},
            },
            {
                "name": "order_status",
                "type": "enum",
                "description": "Fulfilment state of the order.",
                "aliases": ["status"],
                "values": ["pending", "paid", "shipped", "delivered", "cancelled", "refunded"],
                "value_aliases": {"cancelled": ["canceled"]},
            },
            {
                "name": "shipping_country",
                "type": "string",
                "description": "Destination country of the shipment.",
                "aliases": ["country", "ship to country"],
            },
            {
                "name": "item_count",
                "type": "integer",
                "description": "Number of items in the order.",
                "aliases": ["items", "quantity"],
            },
            {
                "name": "is_gift",
                "type": "boolean",
                "description": "Whether the order is marked as a gift.",
                "aliases": ["gift"],
            },
        ],
    },
    "product": {
        "entity": "product",
        "description": "An item in the product catalogue.",
        "fields": [
            {
                "name": "sku",
                "type": "string",
                "required": True,
                "description": "Stock keeping unit code.",
                "aliases": ["sku code", "item code"],
            },
            {
                "name": "product_name",
                "type": "string",
                "description": "Customer-facing product title.",
                "aliases": ["title", "name"],
            },
            {
                "name": "category",
                "type": "enum",
                "description": "Merchandising category.",
                "values": ["electronics", "apparel", "home", "grocery", "beauty", "toys"],
            },
            {"name": "unit_price", "type": "number", "description": "Selling price of one unit.", "aliases": ["price"]},
            {
                "name": "stock_qty",
                "type": "integer",
                "description": "Units currently in stock.",
                "aliases": ["stock", "inventory"],
            },
            {
                "name": "weight_kg",
                "type": "number",
                "description": "Shipping weight of one unit in kilograms.",
                "aliases": ["weight"],
            },
            {
                "name": "is_active",
                "type": "boolean",
                "description": "Whether the product is currently sold.",
                "aliases": ["active", "enabled"],
            },
            {
                "name": "launch_date",
                "type": "date",
                "description": "Date the product went on sale.",
                "aliases": ["released", "release date"],
            },
            {
                "name": "brand",
                "type": "string",
                "description": "Manufacturer or brand name.",
                "aliases": ["manufacturer"],
            },
        ],
    },
}

# --------------------------------------------------------------------------- column-name pools

NAMES: dict[str, dict[str, dict[str, list[str]]]] = {
    "customer": {
        "customer_id": {
            "easy": ["customer_id", "Customer ID", "cust_id"],
            "medium": ["CustID", "client_no", "acct #", "CustomerNumber"],
            "hard": ["kundennummer", "numero_cliente", "party_key", "entity_ref"],
        },
        "email": {
            "easy": ["email", "Email Address"],
            "medium": ["E-Mail", "emailAddr", "contact_mail", "mail"],
            "hard": ["correo", "courriel", "login", "primary_contact"],
        },
        "full_name": {
            "easy": ["name", "Customer Name", "full_name"],
            "medium": ["fullName", "display_name", "cust_nm", "contact_person"],
            "hard": ["nombre", "nom_complet", "holder", "who"],
        },
        "phone": {
            "easy": ["phone", "Phone Number"],
            "medium": ["tel", "mobile", "msisdn", "PhoneNo"],
            "hard": ["telefono", "rufnummer", "dial", "contact_2"],
        },
        "signup_date": {
            "easy": ["signup_date", "joined", "created_at"],
            "medium": ["reg_dt", "SignupDate", "since", "onboarded"],
            "hard": ["fecha_alta", "first_seen", "cohort_day", "date_1"],
        },
        "lifetime_value": {
            "easy": ["lifetime_value", "LTV", "total_spent"],
            "medium": ["clv", "revenue_total", "TotalSpend", "spend"],
            "hard": ["valor_cliente", "umsatz", "gmv", "amt"],
        },
        "status": {
            "easy": ["status", "account status"],
            "medium": ["acct_state", "Lifecycle", "stage"],
            "hard": ["estado", "flag_s", "phase"],
        },
        "marketing_opt_in": {
            "easy": ["marketing_opt_in", "newsletter", "subscribed"],
            "medium": ["optin", "email_ok", "promo_consent"],
            "hard": ["acepta_publicidad", "gdpr_flag", "mkt"],
        },
    },
    "order": {
        "order_id": {
            "easy": ["order_id", "Order Number"],
            "medium": ["OrderNo", "ord_id", "txn_id", "PO #"],
            "hard": ["pedido", "bestellnummer", "doc_ref", "key"],
        },
        "customer_ref": {
            "easy": ["customer_ref", "customer id"],
            "medium": ["cust_no", "buyerId", "client_ref"],
            "hard": ["kunde", "comprador", "party", "bill_to"],
        },
        "order_date": {
            "easy": ["order_date", "ordered at", "purchase date"],
            "medium": ["ord_dt", "OrderDate", "placed_on", "txn_date"],
            "hard": ["fecha", "datum", "booked", "d1"],
        },
        "total_amount": {
            "easy": ["total_amount", "total", "order total"],
            "medium": ["grand_total", "amt_incl_tax", "OrderValue", "gross"],
            "hard": ["importe", "betrag", "sum", "val"],
        },
        "currency": {
            "easy": ["currency"],
            "medium": ["ccy", "curr", "CurrencyCode"],
            "hard": ["moneda", "waehrung", "unit"],
        },
        "order_status": {
            "easy": ["order_status", "status"],
            "medium": ["fulfilment_state", "OrderState", "ord_stat"],
            "hard": ["estado_pedido", "zustand", "stage"],
        },
        "shipping_country": {
            "easy": ["shipping_country", "country", "ship to country"],
            "medium": ["ship_ctry", "dest_country", "DeliveryCountry"],
            "hard": ["pais_envio", "land", "region_1"],
        },
        "item_count": {
            "easy": ["item_count", "items", "quantity"],
            "medium": ["qty", "num_items", "ItemCnt", "units"],
            "hard": ["cantidad", "anzahl", "n"],
        },
        "is_gift": {
            "easy": ["is_gift", "gift"],
            "medium": ["gift_flag", "GiftWrap", "is_present"],
            "hard": ["regalo", "geschenk", "flag_g"],
        },
    },
    "product": {
        "sku": {
            "easy": ["sku", "SKU Code", "item code"],
            "medium": ["ItemNo", "prod_code", "article_id", "part #"],
            "hard": ["artikelnummer", "codigo", "ref_1", "key"],
        },
        "product_name": {
            "easy": ["product_name", "title", "name"],
            "medium": ["ProductTitle", "prod_nm", "item_desc", "label"],
            "hard": ["bezeichnung", "nombre_producto", "text_1", "what"],
        },
        "category": {
            "easy": ["category"],
            "medium": ["cat", "ProductCategory", "dept", "segment"],
            "hard": ["kategorie", "familia", "group_2"],
        },
        "unit_price": {
            "easy": ["unit_price", "price"],
            "medium": ["UnitPrice", "list_px", "rrp", "sell_price"],
            "hard": ["precio", "preis", "amount", "v1"],
        },
        "stock_qty": {
            "easy": ["stock_qty", "stock", "inventory"],
            "medium": ["on_hand", "QtyAvailable", "inv_cnt", "soh"],
            "hard": ["bestand", "existencias", "level"],
        },
        "weight_kg": {
            "easy": ["weight_kg", "weight"],
            "medium": ["wt", "ship_weight", "WeightKG", "mass"],
            "hard": ["gewicht", "peso", "dim_1"],
        },
        "is_active": {
            "easy": ["is_active", "active", "enabled"],
            "medium": ["live_flag", "IsListed", "sellable"],
            "hard": ["aktiv", "vigente", "flag_a"],
        },
        "launch_date": {
            "easy": ["launch_date", "released", "release date"],
            "medium": ["go_live_dt", "LaunchDate", "intro_date", "available_from"],
            "hard": ["erscheinungsdatum", "fecha_lanzamiento", "d0"],
        },
        "brand": {
            "easy": ["brand", "manufacturer"],
            "medium": ["mfr", "BrandName", "make", "vendor"],
            "hard": ["marca", "hersteller", "maker_x"],
        },
    },
}

DISTRACTORS = {
    "notes": "text",
    "internal_comment": "text",
    "row_hash": "hash",
    "etl_loaded_at": "date",
    "source_system": "system",
    "updated_by": "user",
    "score_v2": "float",
    "legacy_code": "code",
    "tmp_col": "text",
    "batch_id": "int",
    "is_deleted": "bool",
    "_rev": "int",
}

# raw label -> canonical value (None = means unknown); tier: rules alias hit or not
LABELS: dict[str, dict[str, dict[str, str | None]]] = {
    "customer.status": {
        "easy": {
            "Active": "active",
            "ACTIVE": "active",
            "live": "active",
            "Trial": "trial",
            "trialing": "trial",
            "Cancelled": "churned",
            "churned": "churned",
        },
        "hard": {
            "Paying": "active",
            "activo": "active",
            "current": "active",
            "Free Trial": "trial",
            "eval": "trial",
            "prueba": "trial",
            "closed": "churned",
            "ex-customer": "churned",
            "gekündigt": "churned",
            "Lapsed": "churned",
            "TBD": None,
            "unbekannt": None,
        },
    },
    "order.currency": {
        "easy": {"USD": "USD", "usd": "USD", "EUR": "EUR", "€": "EUR", "GBP": "GBP", "$": "USD", "INR": "INR"},
        "hard": {
            "US Dollar": "USD",
            "dollars": "USD",
            "Euro": "EUR",
            "pound sterling": "GBP",
            "£ (GBP)": "GBP",
            "rupees": "INR",
            "₹": "INR",
            "Rs.": "INR",
            "XXX": None,
        },
    },
    "order.order_status": {
        "easy": {
            "pending": "pending",
            "Paid": "paid",
            "SHIPPED": "shipped",
            "delivered": "delivered",
            "canceled": "cancelled",
            "Refunded": "refunded",
        },
        "hard": {
            "awaiting payment": "pending",
            "on hold": "pending",
            "payment received": "paid",
            "in transit": "shipped",
            "dispatched": "shipped",
            "out for delivery": "shipped",
            "received by customer": "delivered",
            "entregado": "delivered",
            "storniert": "cancelled",
            "voided": "cancelled",
            "money back": "refunded",
            "reembolsado": "refunded",
            "???": None,
        },
    },
    "product.category": {
        "easy": {
            "Electronics": "electronics",
            "apparel": "apparel",
            "HOME": "home",
            "grocery": "grocery",
            "Beauty": "beauty",
            "toys": "toys",
        },
        "hard": {
            "Consumer Electronics": "electronics",
            "gadgets": "electronics",
            "Clothing": "apparel",
            "fashion": "apparel",
            "Kitchen & Dining": "home",
            "furniture": "home",
            "Food": "grocery",
            "snacks": "grocery",
            "cosmetics": "beauty",
            "skincare": "beauty",
            "juguetes": "toys",
            "Spielzeug": "toys",
            "misc": None,
        },
    },
}

# --------------------------------------------------------------------------- value generators

FIRST = [
    "Alice",
    "Bob",
    "Carla",
    "Dev",
    "Erin",
    "Farah",
    "Gus",
    "Hana",
    "Ivan",
    "Jo",
    "Kai",
    "Lena",
    "Mateo",
    "Nia",
    "Omar",
    "Priya",
    "Quinn",
    "Rosa",
    "Sven",
    "Tara",
    "Uma",
    "Viktor",
    "Wen",
    "Yusuf",
    "Zoe",
]
LAST = [
    "Smith",
    "Garcia",
    "Okafor",
    "Nguyen",
    "Müller",
    "Rossi",
    "Kim",
    "Patel",
    "Silva",
    "Novak",
    "Haddad",
    "Larsen",
    "Tanaka",
    "Dubois",
    "Kowalski",
]
DOMAINS = ["example.com", "mail.example", "corp.example", "shop.example"]
COUNTRIES = ["United States", "Germany", "India", "France", "Brazil", "Japan", "Canada", "Spain", "UK", "Mexico"]
BRANDS = ["Acme", "Northwind", "Globex", "Initech", "Umbrella", "Stark", "Wayne", "Hooli", "Vandelay", "Soylent"]
PRODUCTS = [
    "Wireless Mouse",
    "Cotton T-Shirt",
    "Ceramic Mug",
    "Organic Oats",
    "Face Serum",
    "Puzzle Cube",
    "USB-C Cable",
    "Denim Jacket",
    "Desk Lamp",
    "Green Tea",
    "Lip Balm",
    "Toy Robot",
    "Headphones",
    "Wool Scarf",
    "Throw Pillow",
    "Olive Oil",
    "Shampoo",
    "Board Game",
]

DATE_FMTS = ["%Y-%m-%d", "%m/%d/%Y", "%d.%m.%Y", "%d %b %Y", "%Y/%m/%d", "%d/%m/%Y"]
BOOL_STYLES = [("Y", "N"), ("true", "false"), ("1", "0"), ("yes", "no"), ("TRUE", "FALSE"), ("si", "no")]


def _money(rng: random.Random, style: str, lo: float, hi: float) -> str:
    v = round(rng.uniform(lo, hi), 2)
    if style == "eur":
        whole, frac = f"{v:,.2f}".split(".")
        return whole.replace(",", ".") + "," + frac + " €"
    if style == "usd":
        return f"${v:,.2f}"
    if style == "plain":
        return f"{v:.2f}"
    return f"{v:,.2f}"


def _phone(rng: random.Random, style: str) -> str:
    a, b, c = rng.randint(200, 989), rng.randint(200, 999), rng.randint(1000, 9999)
    return {
        "us": f"({a}) {b}-{c}",
        "dots": f"{a}.{b}.{c}",
        "intl": f"+44 20 {b}{c % 10} {c}",
        "plain": f"{a}{b}{c}",
        "dash": f"+1-{a}-{b}-{c}",
    }[style]


@dataclass
class Source:
    id: str
    schema: str
    df: pd.DataFrame
    truth: dict[str, str]  # column -> field | UNMAPPED
    tier: dict[str, str]  # column -> easy|medium|hard|distractor
    labels: dict[str, dict[str, str | None]] = field(default_factory=dict)  # column -> {raw: canon|None}
    label_tier: dict[str, dict[str, str]] = field(default_factory=dict)


def _gen_column(rng: random.Random, schema: str, fname: str, n: int, fmt: dict) -> tuple[list, dict]:
    labels: dict[str, str | None] = {}
    label_tier: dict[str, str] = {}
    start = date(2019, 1, 1)
    key = f"{schema}.{fname}"
    if key in LABELS:
        pool = [(raw, canon, "easy") for raw, canon in LABELS[key]["easy"].items()] + [
            (raw, canon, "hard") for raw, canon in LABELS[key]["hard"].items()
        ]
        chosen = rng.sample(pool, k=min(len(pool), rng.randint(4, 7)))
        for raw, canon, t in chosen:
            labels[raw], label_tier[raw] = canon, t
        vals = [rng.choice(chosen)[0] for _ in range(n)]
        return vals, {"labels": labels, "label_tier": label_tier}

    def d() -> str:
        x = start + timedelta(days=rng.randint(0, 2000))
        return x.strftime(fmt["date"])

    t, f_, b = rng.randint, fmt, fmt["bool"]
    gens = {
        "customer_id": lambda: f"{fmt['prefix']}{t(10000, 99999)}",
        "email": lambda: (
            f"{rng.choice(FIRST).lower()}.{rng.choice(LAST).lower().replace('ü', 'u')}{t(1, 99)}@{rng.choice(DOMAINS)}"
        ),
        "full_name": lambda: f"{rng.choice(FIRST)} {rng.choice(LAST)}",
        "phone": lambda: _phone(rng, f_["phone"]),
        "signup_date": d,
        "order_date": d,
        "launch_date": d,
        "lifetime_value": lambda: _money(rng, f_["money"], 0, 9000),
        "marketing_opt_in": lambda: rng.choice(b),
        "is_gift": lambda: rng.choice(b),
        "is_active": lambda: rng.choice(b),
        "order_id": lambda: f"{fmt['prefix']}{t(100000, 999999)}",
        "customer_ref": lambda: f"C-{t(10000, 99999)}",
        "total_amount": lambda: _money(rng, f_["money"], 5, 2500),
        "shipping_country": lambda: rng.choice(COUNTRIES),
        "item_count": lambda: str(t(1, 12)),
        "sku": lambda: f"{rng.choice('ABCDEFGH')}{rng.choice('XYZ')}-{t(1000, 9999)}",
        "product_name": lambda: rng.choice(PRODUCTS),
        "unit_price": lambda: _money(rng, f_["money"], 1, 400),
        "stock_qty": lambda: str(t(0, 900)),
        "weight_kg": lambda: f"{rng.uniform(0.05, 12):.2f}".replace(".", "," if f_["money"] == "eur" else "."),
        "brand": lambda: rng.choice(BRANDS),
    }
    return [gens[fname]() for _ in range(n)], {}


def _gen_distractor(rng: random.Random, kind: str, n: int, fmt: dict) -> list:
    start = date(2023, 1, 1)
    g = {
        "text": lambda: rng.choice(["call back", "VIP", "dup?", "check address", "", "migrated", "see ticket 88"]),
        "hash": lambda: f"{rng.getrandbits(128):032x}",
        "date": lambda: (start + timedelta(days=rng.randint(0, 600))).strftime("%Y-%m-%dT%H:%M:%S"),
        "system": lambda: rng.choice(["sap", "legacy_crm", "shopify", "csv_import"]),
        "user": lambda: rng.choice(["etl_bot", "admin", "jsmith", "svc_sync"]),
        "float": lambda: f"{rng.random():.4f}",
        "code": lambda: rng.choice(["A1", "B7", "Z9", "Q3", "K2"]),
        "int": lambda: str(rng.randint(1, 40)),
        "bool": lambda: rng.choice(fmt["bool"]),
    }[kind]
    return [g() for _ in range(n)]


def generate(
    n_per_schema: int = 20, rows: int = 30, seed: int = 7, tier_weights: tuple[float, float, float] = (0.34, 0.33, 0.33)
) -> list[Source]:
    rng = random.Random(seed)
    out: list[Source] = []
    for schema_name, spec in SCHEMAS.items():
        fields = [f["name"] for f in spec["fields"]]
        for i in range(n_per_schema):
            fmt = {
                "date": rng.choice(DATE_FMTS),
                "bool": rng.choice(BOOL_STYLES),
                "money": rng.choice(["eur", "usd", "plain", "comma"]),
                "phone": rng.choice(["us", "dots", "intl", "plain", "dash"]),
                "prefix": rng.choice(["", "C-", "ID", "X"]),
            }
            chosen = [f for f in fields if rng.random() < 0.85]
            req = next(f["name"] for f in spec["fields"] if f.get("required"))
            if req not in chosen:
                chosen.insert(0, req)
            while len(chosen) < 4:
                extra = rng.choice([f for f in fields if f not in chosen])
                chosen.append(extra)
            cols: dict[str, list] = {}
            truth: dict[str, str] = {}
            tier: dict[str, str] = {}
            labels: dict[str, dict] = {}
            label_tier: dict[str, dict] = {}
            for fname in chosen:
                t = rng.choices(TIERS, weights=tier_weights)[0]
                options = [n for n in NAMES[schema_name][fname][t] if n not in cols]
                if not options:
                    continue
                cname = rng.choice(options)
                vals, extra = _gen_column(rng, schema_name, fname, rows, fmt)
                for r in range(rows):  # ~6% missing cells
                    if rng.random() < 0.06 and fname != req:
                        vals[r] = rng.choice(["", "N/A", "null"])
                cols[cname], truth[cname], tier[cname] = vals, fname, t
                if extra:
                    labels[cname], label_tier[cname] = extra["labels"], extra["label_tier"]
            for dname in rng.sample(sorted(DISTRACTORS), k=rng.randint(1, 3)):
                if dname in cols:
                    continue
                cols[dname] = _gen_distractor(rng, DISTRACTORS[dname], rows, fmt)
                truth[dname], tier[dname] = UNMAPPED, "distractor"
            order = list(cols)
            rng.shuffle(order)
            df = pd.DataFrame({c: cols[c] for c in order}, dtype=object)
            out.append(
                Source(
                    f"{schema_name}-{i:02d}",
                    schema_name,
                    df,
                    {c: truth[c] for c in order},
                    {c: tier[c] for c in order},
                    labels,
                    label_tier,
                )
            )
    return out


def schemas() -> dict[str, CanonicalSchema]:
    return {k: CanonicalSchema.model_validate(v) for k, v in SCHEMAS.items()}


def fingerprint(sources: list[Source]) -> str:
    h = hashlib.sha256()
    for s in sources:
        h.update(s.id.encode())
        h.update(s.df.to_csv(index=False).encode())
        h.update(json.dumps([s.truth, s.labels], sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def save(sources: list[Source], root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    meta = {}
    for s in sources:
        s.df.to_csv(root / f"{s.id}.csv", index=False)
        meta[s.id] = {
            "schema": s.schema,
            "truth": s.truth,
            "tier": s.tier,
            "labels": s.labels,
            "label_tier": s.label_tier,
        }
    (root / "ground_truth.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    for name, spec in SCHEMAS.items():
        import yaml

        (root / f"{name}.schema.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

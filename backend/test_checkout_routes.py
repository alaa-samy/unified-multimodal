"""Tests for the in-memory checkout routes in main.py.

Gap-list point 1: the frontend (useCart.tsx / CartDrawer.tsx) calls
/checkout/* on the RUNNING app (uvicorn main:app), but those routes lived
only in server.py -- so every "Add to cart" hit a 404. These tests pin the
contract the frontend expects:

- POST /checkout/cart/add/{product_id}?session_id=... -> {"status": "success"}
- GET  /checkout/cart?session_id=...                  -> {"items": [...]}
- POST /checkout/order?session_id=...                 -> {"order_id": N}, cart cleared
- POST /checkout/order with empty cart                -> 400
"""

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def _sid() -> str:
    return f"test-{uuid.uuid4().hex[:8]}"


def test_add_to_cart_success():
    sid = _sid()
    r = client.post(f"/checkout/cart/add/42?session_id={sid}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    assert "42" in body["message"]


def test_get_cart_reflects_additions():
    sid = _sid()
    client.post(f"/checkout/cart/add/7?session_id={sid}")
    client.post(f"/checkout/cart/add/7?session_id={sid}")
    client.post(f"/checkout/cart/add/13?session_id={sid}")
    r = client.get(f"/checkout/cart?session_id={sid}")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 3
    assert items.count({"product_id": 7}) == 2


def test_place_order_returns_order_id_and_clears_cart():
    sid = _sid()
    client.post(f"/checkout/cart/add/5?session_id={sid}")
    client.post(f"/checkout/cart/add/9?session_id={sid}")
    r = client.post(f"/checkout/order?session_id={sid}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    assert isinstance(body["order_id"], int)
    assert body["item_count"] == 2
    # cart must be emptied after ordering
    r2 = client.get(f"/checkout/cart?session_id={sid}")
    assert r2.json()["items"] == []
    # ordering again on the empty cart fails with 400
    assert client.post(f"/checkout/order?session_id={sid}").status_code == 400


def test_order_on_unknown_session_is_400():
    r = client.post(f"/checkout/order?session_id={_sid()}")
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_sessions_are_isolated():
    a, b = _sid(), _sid()
    client.post(f"/checkout/cart/add/1?session_id={a}")
    r = client.get(f"/checkout/cart?session_id={b}")
    assert r.json()["items"] == []

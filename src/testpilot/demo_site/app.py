"""FastAPI-served demo e-commerce site (NovaShop) for autonomous QA testing."""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

PRODUCTS = [
    {
        "id": 1,
        "name": "Wireless Headphones",
        "category": "Audio",
        "price": 79.99,
        "in_stock": True,
    },
    {
        "id": 2,
        "name": "Mechanical Keyboard",
        "category": "Peripherals",
        "price": 129.00,
        "in_stock": True,
    },
    {
        "id": 3,
        "name": "USB-C Hub",
        "category": "Accessories",
        "price": 39.50,
        "in_stock": True,
    },
    {
        "id": 4,
        "name": "Ergonomic Mouse",
        "category": "Peripherals",
        "price": 59.00,
        "in_stock": True,
    },
]

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NovaShop — Electronics Store</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, sans-serif; margin: 0; padding: 0; background: #f8fafc; color: #0f172a; }
    header {
      background: #0f172a; color: #fff; padding: 14px 24px;
      display: flex; align-items: center; justify-content: space-between;
    }
    nav { display: flex; gap: 18px; align-items: center; }
    nav a { color: #e2e8f0; text-decoration: none; font-weight: 500; }
    nav a:hover { color: #fff; }
    .container { max-width: 960px; margin: 24px auto; padding: 0 16px; }
    .search-bar { display: flex; gap: 8px; margin-bottom: 20px; }
    .search-bar input { flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 6px; }
    .search-bar button { padding: 10px 18px; background: #2563eb; color: #fff; border: none; border-radius: 6px; cursor: pointer; }
    .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; }
    .card h3 { margin: 0 0 6px 0; }
    .price { font-weight: 700; color: #0f172a; margin-bottom: 12px; }
    .btn { padding: 8px 14px; background: #16a34a; color: #fff; border: none; border-radius: 6px; cursor: pointer; }
    .btn-secondary { background: #475569; }
    #status-banner { margin: 12px 0; padding: 10px; border-radius: 6px; background: #e0f2fe; color: #0369a1; display: none; }
    #cart-panel { margin-top: 24px; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; }

    /* Intentional mobile responsiveness bug: fixed wide container causes horizontal overflow
       and overlapping promo banner covers interactive buttons on narrow viewports */
    @media (max-width: 480px) {
      .grid { grid-template-columns: repeat(2, 260px); }
      .promo-sticky {
        position: fixed; bottom: 0; left: 0; width: 100%; height: 140px;
        background: #f59e0b; color: #111827; padding: 16px; z-index: 999;
      }
      nav { display: none; }
    }
    @media (min-width: 481px) {
      .promo-sticky { display: none; }
    }
  </style>
</head>
<body>
  <header>
    <strong>NovaShop</strong>
    <nav aria-label="Main navigation">
      <a href="/" id="nav-home">Home</a>
      <a href="/#catalog" id="nav-catalog">Catalog</a>
      <a href="/deals" id="nav-deals">Deals</a>
      <a href="#cart-panel" id="nav-cart">Cart (<span id="cart-count">0</span>)</a>
    </nav>
  </header>

  <main class="container">
    <h1>Featured Electronics</h1>
    <div id="status-banner" role="status"></div>

    <form class="search-bar" id="search-form" onsubmit="handleSearch(event)">
      <input id="search-input" type="text" placeholder="Search products (e.g. Headphones, Keyboard)..." aria-label="Search products" />
      <button type="submit" id="search-btn">Search</button>
      <button type="button" id="reset-search-btn" class="btn-secondary" onclick="resetSearch()">Reset</button>
    </form>

    <section id="catalog" class="grid" aria-label="Product catalog"></section>

    <section id="cart-panel" aria-label="Shopping cart">
      <h2>Shopping Cart</h2>
      <ul id="cart-items"></ul>
      <p><strong>Total: $<span id="cart-total">0.00</span></strong></p>
    </section>
  </main>

  <div class="promo-sticky" id="mobile-promo">
    <strong>Flash Sale!</strong> Use code NOVA10 at checkout.
  </div>

  <script>
    const INITIAL_PRODUCTS = __PRODUCTS_JSON__;
    const cart = [];

    function renderProducts(items) {
      const grid = document.getElementById("catalog");
      grid.innerHTML = "";
      if (!items.length) {
        grid.innerHTML = "<p id='no-results'>No products found.</p>";
        return;
      }
      for (const p of items) {
        const card = document.createElement("article");
        card.className = "card";
        card.innerHTML = `
          <h3>${p.name}</h3>
          <p class="category">${p.category}</p>
          <p class="price">$${p.price.toFixed(2)}</p>
          <button class="btn" id="add-to-cart-${p.id}" onclick="addToCart(${p.id})">Add to Cart</button>
        `;
        grid.appendChild(card);
      }
    }

    function showStatus(msg) {
      const el = document.getElementById("status-banner");
      el.textContent = msg;
      el.style.display = "block";
    }

    async function handleSearch(event) {
      event.preventDefault();
      const query = document.getElementById("search-input").value;
      const resp = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
      const data = await resp.json();
      // Intentional bug: if backend returns 500, data.items is undefined -> TypeError
      renderProducts(data.items);
    }

    function resetSearch() {
      document.getElementById("search-input").value = "";
      renderProducts(INITIAL_PRODUCTS);
    }

    function addToCart(productId) {
      // Intentional bug: product id 2 triggers a JS TypeError on undefined metadata
      if (productId === 2) {
        const brokenMeta = undefined;
        console.log(brokenMeta.price);
      }
      const product = INITIAL_PRODUCTS.find((p) => p.id === productId);
      if (!product) return;
      cart.push(product);
      renderCart();
      showStatus(`Added ${product.name} to cart.`);
    }

    function renderCart() {
      const list = document.getElementById("cart-items");
      list.innerHTML = "";
      let total = 0;
      for (const item of cart) {
        total += item.price;
        const li = document.createElement("li");
        li.textContent = `${item.name} - $${item.price.toFixed(2)}`;
        list.appendChild(li);
      }
      document.getElementById("cart-count").textContent = String(cart.length);
      document.getElementById("cart-total").textContent = total.toFixed(2);
    }

    renderProducts(INITIAL_PRODUCTS);
  </script>
</body>
</html>
"""


def create_demo_site_app() -> FastAPI:
    """Create the NovaShop FastAPI demo website with intentional QA bugs."""
    import json

    site = FastAPI(title="NovaShop Demo Site")
    rendered_html = _HTML_PAGE.replace("__PRODUCTS_JSON__", json.dumps(PRODUCTS))

    @site.get("/", response_class=HTMLResponse)
    def home() -> str:
        return rendered_html

    @site.get("/api/products")
    def list_products() -> dict[str, list[dict]]:
        return {"items": PRODUCTS}

    @site.get("/api/search")
    def search_products(q: str = Query(default="")) -> JSONResponse:
        # Intentional bug 1: query "discount" or "sale" triggers a 500 server error
        if q.strip().lower() in {"discount", "sale"}:
            raise HTTPException(status_code=500, detail="Search index failure.")

        # Intentional bug 2: case-sensitive exact substring check fails for lowercase queries
        # like "keyboard" against "Mechanical Keyboard"
        if not q:
            return JSONResponse({"items": PRODUCTS})
        matches = [p for p in PRODUCTS if q in p["name"]]
        return JSONResponse({"items": matches})

    return site


demo_site_app = create_demo_site_app()

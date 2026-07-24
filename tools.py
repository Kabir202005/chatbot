from datetime import date
from typing import Optional

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from database import get_connection


# ============================================================
# CONFIGURATION
# ============================================================

CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "ecommerce_policies"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ============================================================
# TOOL 1: LIST AVAILABLE PRODUCTS
# ============================================================

@tool
def list_available_products() -> str:
    """
    List all products that are currently available in stock.

    Use this tool when the customer:
    - asks what products are available
    - asks what products the store sells
    - asks to see the product catalog
    - asks which products are in stock
    """

    try:
        conn = get_connection()

        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT id, name, base_price, stock
            FROM products
            WHERE stock > 0
            ORDER BY name
            """
        )

        products = cursor.fetchall()

        conn.close()

        if not products:
            return "Currently, there are no products available in stock."

        result = "Available products:\n"

        for product in products:

            product_id = product[0]
            name = product[1]
            price = product[2]
            stock = product[3]

            result += (
                f"- {name} "
                f"(Product ID: {product_id}) - "
                f"₹{price:,.2f} - "
                f"{stock} units in stock\n"
            )

        return result.strip()

    except Exception as e:

        return (
            "Sorry, I could not retrieve the available products "
            f"at the moment. Error: {str(e)}"
        )


# ============================================================
# TOOL 2: GET PRODUCT PRICE
# ============================================================

@tool
def get_product_price(product_name: str) -> str:
    """
    Get the current effective price of a product.

    This checks active special promotions first.
    If an active promotion exists, the promotional discount
    is applied to the base price.

    Use this tool when the customer asks:
    - How much is a product?
    - What is the price of a product?
    - Is there a sale on a product?
    - What is the current price?
    """

    try:

        conn = get_connection()

        cursor = conn.cursor()

        # ----------------------------------------------------
        # Find product
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT id, name, base_price, stock
            FROM products
            WHERE LOWER(name) LIKE LOWER(?)
            LIMIT 1
            """,
            (f"%{product_name}%",)
        )

        product = cursor.fetchone()

        if not product:

            conn.close()

            return (
                f"Sorry, I could not find a product matching "
                f"'{product_name}'."
            )

        product_id = product[0]
        name = product[1]
        base_price = float(product[2])
        stock = product[3]

        # ----------------------------------------------------
        # Check active promotion
        # ----------------------------------------------------

        today = date.today().isoformat()

        cursor.execute(
            """
            SELECT event_name, discount_percent
            FROM special_discounts
            WHERE product_id = ?
            AND start_date <= ?
            AND end_date >= ?
            ORDER BY discount_percent DESC
            LIMIT 1
            """,
            (
                product_id,
                today,
                today
            )
        )

        promotion = cursor.fetchone()

        conn.close()

        # ----------------------------------------------------
        # Calculate effective price
        # ----------------------------------------------------

        if promotion:

            event_name = promotion[0]
            discount_percent = float(promotion[1])

            discount_amount = (
                base_price * discount_percent / 100
            )

            current_price = (
                base_price - discount_amount
            )

            return (
                f"Product: {name}\n"
                f"Original Price: ₹{base_price:,.2f}\n"
                f"Promotion: {event_name}\n"
                f"Discount: {discount_percent:.1f}%\n"
                f"Current Price: ₹{current_price:,.2f}\n"
                f"Stock Available: {stock}"
            )

        return (
            f"Product: {name}\n"
            f"Current Price: ₹{base_price:,.2f}\n"
            f"No active promotion is currently available.\n"
            f"Stock Available: {stock}"
        )

    except Exception as e:

        return (
            "Sorry, I could not retrieve the product price "
            f"at the moment. Error: {str(e)}"
        )


# ============================================================
# TOOL 3: CHECK PRODUCT STOCK
# ============================================================

@tool
def check_product_stock(product_name: str) -> str:
    """
    Check whether a product is currently in stock.

    Use this tool when the customer asks:
    - Is this product available?
    - Do you have this product?
    - Is this item in stock?
    - How many units are available?
    """

    try:

        conn = get_connection()

        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT name, stock
            FROM products
            WHERE LOWER(name) LIKE LOWER(?)
            LIMIT 1
            """,
            (f"%{product_name}%",)
        )

        product = cursor.fetchone()

        conn.close()

        if not product:

            return (
                f"Sorry, I could not find a product matching "
                f"'{product_name}'."
            )

        name = product[0]
        stock = product[1]

        if stock > 0:

            return (
                f"Yes. {name} is currently in stock. "
                f"Available quantity: {stock}."
            )

        return (
            f"Sorry, {name} is currently out of stock."
        )

    except Exception as e:

        return (
            "Sorry, I could not check the product stock "
            f"at the moment. Error: {str(e)}"
        )


# ============================================================
# TOOL 4: EVALUATE DISCOUNT REQUEST
# ============================================================

@tool
def evaluate_discount_request(
    product_name: str,
    requested_discount: float
) -> str:
    """
    Evaluate whether a customer's requested discount is allowed.

    The requested discount is compared with the product's
    maximum allowed base discount.

    IMPORTANT:
    This tool validates discounts against business rules.
    The AI must not approve a discount beyond the allowed limit.
    """

    try:

        conn = get_connection()

        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT name, base_price, max_base_discount
            FROM products
            WHERE LOWER(name) LIKE LOWER(?)
            LIMIT 1
            """,
            (f"%{product_name}%",)
        )

        product = cursor.fetchone()

        conn.close()

        if not product:

            return (
                f"Sorry, I could not find a product matching "
                f"'{product_name}'."
            )

        name = product[0]
        base_price = float(product[1])
        max_discount = float(product[2])

        requested_discount = float(
            requested_discount
        )

        # ----------------------------------------------------
        # Validate discount range
        # ----------------------------------------------------

        if requested_discount < 0:

            return (
                "The requested discount cannot be negative."
            )

        # ----------------------------------------------------
        # Check discount limit
        # ----------------------------------------------------

        if requested_discount > max_discount:

            return (
                "Discount request rejected.\n"
                f"Product: {name}\n"
                f"Requested Discount: "
                f"{requested_discount:.1f}%\n"
                f"Maximum Allowed Discount: "
                f"{max_discount:.1f}%\n"
                "The requested discount exceeds the "
                "maximum discount allowed by business rules."
            )

        # ----------------------------------------------------
        # Calculate final price
        # ----------------------------------------------------

        discount_amount = (
            base_price * requested_discount / 100
        )

        final_price = (
            base_price - discount_amount
        )

        return (
            "Discount approved.\n"
            f"Product: {name}\n"
            f"Requested Discount: "
            f"{requested_discount:.1f}%\n"
            f"Maximum Allowed Discount: "
            f"{max_discount:.1f}%\n"
            f"Final Price: ₹{final_price:,.2f}"
        )

    except ValueError:

        return (
            "Invalid discount value. "
            "Please provide the discount as a number."
        )

    except Exception as e:

        return (
            "Sorry, I could not evaluate the discount "
            f"request. Error: {str(e)}"
        )


# ============================================================
# TOOL 5: SEARCH BUSINESS POLICIES
# ============================================================

@tool
def search_business_policies(query: str) -> str:
    """
    Search the business policy knowledge base.

    This tool retrieves information about:
    - Return policy
    - Shipping policy
    - Store hours
    - Bulk discounts
    - Payment policy
    - Order cancellation policy

    Use this tool whenever the customer asks about
    store rules, policies, delivery, returns, payments,
    cancellations, opening hours, or bulk discounts.
    """

    try:

        print(
            f"\n[RAG TOOL] Searching policy for: {query}"
        )

        # ----------------------------------------------------
        # Create local embedding model
        # ----------------------------------------------------

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        # ----------------------------------------------------
        # Load existing ChromaDB
        # ----------------------------------------------------

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DB_DIR,
            embedding_function=embeddings
        )

        # ----------------------------------------------------
        # Check number of documents
        # ----------------------------------------------------

        try:

            collection_count = (
                vector_store._collection.count()
            )

            print(
                f"[RAG TOOL] Documents in collection: "
                f"{collection_count}"
            )

        except Exception:

            collection_count = 0

        if collection_count == 0:

            return (
                "The business policy knowledge base is "
                "currently empty."
            )

        # ----------------------------------------------------
        # Similarity search
        # ----------------------------------------------------

        results = vector_store.similarity_search_with_score(
            query,
            k=3
        )

        if not results:

            return (
                "No relevant business policy information "
                "was found."
            )

        # ----------------------------------------------------
        # Build response
        # ----------------------------------------------------

        output = []

        for document, score in results:

            category = document.metadata.get(
                "category",
                "general_policy"
            )

            print(
                f"[RAG TOOL] Category: {category} "
                f"| Score: {score}"
            )

            output.append(
                f"{category.replace('_', ' ').title()}:\n"
                f"{document.page_content}"
            )

        return "\n\n".join(output)

    except Exception as e:

        print(
            f"[RAG TOOL ERROR] {str(e)}"
        )

        return (
            "Sorry, I could not search the business "
            f"policy information right now. Error: {str(e)}"
        )


# ============================================================
# ALL TOOLS FOR LANGGRAPH AGENT
# ============================================================

TOOLS = [
    list_available_products,
    get_product_price,
    check_product_stock,
    evaluate_discount_request,
    search_business_policies,
]


# ============================================================
# TEST ALL TOOLS
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TESTING E-COMMERCE TOOLS")
    print("=" * 60)

    # --------------------------------------------------------
    # Test 1: Available Products
    # --------------------------------------------------------

    print("\n1. Available Products")

    print(
        list_available_products.invoke({})
    )

    # --------------------------------------------------------
    # Test 2: Product Price
    # --------------------------------------------------------

    print("\n2. Product Price")

    print(
        get_product_price.invoke(
            {
                "product_name": "Gaming Laptop"
            }
        )
    )

    # --------------------------------------------------------
    # Test 3: Product Stock
    # --------------------------------------------------------

    print("\n3. Product Stock")

    print(
        check_product_stock.invoke(
            {
                "product_name": "Gaming Laptop"
            }
        )
    )

    # --------------------------------------------------------
    # Test 4: Discount Evaluation
    # --------------------------------------------------------

    print("\n4. Discount Evaluation")

    print(
        evaluate_discount_request.invoke(
            {
                "product_name": "Gaming Laptop",
                "requested_discount": 10
            }
        )
    )

    # --------------------------------------------------------
    # Test 5: Business Policy Search
    # --------------------------------------------------------

    print("\n5. Business Policy Search")

    print(
        search_business_policies.invoke(
            {
                "query": "What is your return policy?"
            }
        )
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ALL TOOL TESTS COMPLETED")
    print("=" * 60)
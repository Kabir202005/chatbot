from pathlib import Path
import shutil

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHROMA_DB_DIR = str(
    BASE_DIR / "chroma_db"
)

COLLECTION_NAME = "ecommerce_policies"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# Static Business Policy Documents
# ============================================================

POLICY_DOCUMENTS = [

    Document(

        page_content=(
            "Return Policy. "
            "Customers can return eligible products "
            "within 30 days of delivery. "
            "The product must be unused, "
            "in its original packaging, "
            "and include all accessories. "
            "Products that show signs of damage "
            "caused by the customer may not be "
            "eligible for a return. "
            "Certain clearance items and personalized "
            "products may be non-returnable."
        ),

        metadata={
            "category": "return_policy",
            "source": "business_policy",
            "title": "Return Policy"
        }

    ),

    Document(

        page_content=(
            "Shipping Policy. "
            "Standard shipping usually takes "
            "3 to 5 business days after the order "
            "has been processed. "
            "Express shipping usually takes "
            "1 to 2 business days. "
            "Shipping times may be longer during "
            "major sales, holidays, or periods of "
            "unusually high order volume. "
            "Customers can track their order using "
            "the tracking information provided "
            "after shipment."
        ),

        metadata={
            "category": "shipping_policy",
            "source": "business_policy",
            "title": "Shipping Policy"
        }

    ),

    Document(

        page_content=(
            "Store Hours and Customer Support. "
            "Customer support is available "
            "Monday through Saturday from "
            "9:00 AM to 6:00 PM Indian Standard "
            "Time (IST). "
            "The support team is closed on Sundays "
            "and major public holidays. "
            "Customers can submit questions outside "
            "business hours, and the support team "
            "will respond during the next working period."
        ),

        metadata={
            "category": "store_hours",
            "source": "business_policy",
            "title": "Store Hours"
        }

    ),

    Document(

        page_content=(
            "Bulk Discount Policy. "
            "Customers purchasing large quantities "
            "of products may be eligible for a "
            "bulk discount. "
            "Bulk discount eligibility depends on "
            "the product, quantity ordered, and "
            "current business rules. "
            "Customers should contact the sales team "
            "for a customized bulk order quotation. "
            "The AI assistant must not promise a discount "
            "that exceeds the maximum discount allowed "
            "by the product's business rules."
        ),

        metadata={
            "category": "bulk_discount",
            "source": "business_policy",
            "title": "Bulk Discount Policy"
        }

    ),

    Document(

        page_content=(
            "Payment Policy. "
            "Customers can pay using supported online "
            "payment methods available during checkout. "
            "Payment must be successfully completed "
            "before an order is confirmed. "
            "If a payment fails, customers should retry "
            "using another supported payment method "
            "or contact customer support."
        ),

        metadata={
            "category": "payment_policy",
            "source": "business_policy",
            "title": "Payment Policy"
        }

    ),

    Document(

        page_content=(
            "Order Cancellation Policy. "
            "Customers may request cancellation before "
            "an order has been shipped. "
            "Once an order has been shipped, cancellation "
            "may no longer be possible. "
            "The customer may need to follow the return "
            "policy after delivery."
        ),

        metadata={
            "category": "cancellation_policy",
            "source": "business_policy",
            "title": "Order Cancellation Policy"
        }

    )

]


# ============================================================
# Create Local Embedding Model
# ============================================================

def create_embedding_model():

    print("\nLoading local embedding model...")

    embeddings = HuggingFaceEmbeddings(

        model_name=EMBEDDING_MODEL,

        model_kwargs={
            "device": "cpu"
        },

        encode_kwargs={
            "normalize_embeddings": True
        }

    )

    print(
        "Embedding model loaded successfully."
    )

    return embeddings


# ============================================================
# Delete Existing ChromaDB
# ============================================================

def reset_chroma_database():

    chroma_path = Path(
        CHROMA_DB_DIR
    )

    if chroma_path.exists():

        print(
            "\nRemoving existing ChromaDB..."
        )

        shutil.rmtree(
            chroma_path
        )

        print(
            "Old ChromaDB removed successfully."
        )

    else:

        print(
            "\nNo existing ChromaDB found."
        )


# ============================================================
# Create Fresh ChromaDB
# ============================================================

def create_vector_store(
    embeddings
):

    print(
        "\nCreating fresh ChromaDB..."
    )

    vector_store = Chroma.from_documents(

        documents=POLICY_DOCUMENTS,

        embedding=embeddings,

        collection_name=COLLECTION_NAME,

        persist_directory=CHROMA_DB_DIR

    )

    print(
        "\nDocuments successfully added "
        "to ChromaDB."
    )

    print(
        f"Total documents indexed: "
        f"{len(POLICY_DOCUMENTS)}"
    )

    return vector_store


# ============================================================
# Test Multiple Policy Searches
# ============================================================

def test_vector_search(
    vector_store
):

    test_queries = [

        "What is your return policy?",

        "How many days do I have to return a product?",

        "How long does shipping take?",

        "When is customer support open?",

        "Do you offer bulk discounts?"

    ]


    print(
        "\n" + "=" * 60
    )

    print(
        "TESTING RAG SEARCH"
    )

    print(
        "=" * 60
    )


    for query in test_queries:

        print(
            f"\nQuery: {query}"
        )

        results = vector_store.similarity_search(

            query,

            k=1

        )


        if not results:

            print(
                "No documents found."
            )

            continue


        document = results[0]


        print(
            f"Category: "
            f"{document.metadata.get('category')}"
        )

        print(
            f"Title: "
            f"{document.metadata.get('title')}"
        )

        print(
            f"Content: "
            f"{document.page_content}"
        )

        print(
            "-" * 60
        )


# ============================================================
# Verify Collection
# ============================================================

def verify_database():

    print(
        "\nVerifying ChromaDB..."
    )


    embeddings = create_embedding_model()


    vector_store = Chroma(

        collection_name=COLLECTION_NAME,

        embedding_function=embeddings,

        persist_directory=CHROMA_DB_DIR

    )


    collection = (
        vector_store._collection
    )


    count = collection.count()


    print(
        f"\nDocuments currently stored: "
        f"{count}"
    )


    if count == 0:

        print(
            "WARNING: ChromaDB collection is empty."
        )

    else:

        print(
            "ChromaDB verification successful."
        )


    return vector_store


# ============================================================
# Main RAG Setup
# ============================================================

def setup_rag():

    print(
        "=" * 60
    )

    print(
        "STATIC POLICY RAG SETUP"
    )

    print(
        "=" * 60
    )


    print(
        f"\nEmbedding Model: "
        f"{EMBEDDING_MODEL}"
    )


    print(
        f"ChromaDB Directory: "
        f"{CHROMA_DB_DIR}"
    )


    print(
        f"Collection Name: "
        f"{COLLECTION_NAME}"
    )


    print(
        f"Policy Documents: "
        f"{len(POLICY_DOCUMENTS)}"
    )


    # --------------------------------------------------------
    # Step 1: Reset Existing Database
    # --------------------------------------------------------

    reset_chroma_database()


    # --------------------------------------------------------
    # Step 2: Load Embedding Model
    # --------------------------------------------------------

    embeddings = (
        create_embedding_model()
    )


    # --------------------------------------------------------
    # Step 3: Create Fresh Vector Store
    # --------------------------------------------------------

    vector_store = create_vector_store(

        embeddings

    )


    # --------------------------------------------------------
    # Step 4: Test Retrieval
    # --------------------------------------------------------

    test_vector_search(

        vector_store

    )


    # --------------------------------------------------------
    # Step 5: Verify Database
    # --------------------------------------------------------

    verify_database()


    # --------------------------------------------------------
    # Final Message
    # --------------------------------------------------------

    print(
        "\n" + "=" * 60
    )

    print(
        "RAG SETUP COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 60
    )


    print(
        f"\nChromaDB is stored at:"
    )

    print(
        Path(
            CHROMA_DB_DIR
        ).absolute()
    )


# ============================================================
# Program Entry Point
# ============================================================

if __name__ == "__main__":

    setup_rag()
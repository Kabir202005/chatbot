import sqlite3
from datetime import date
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

DATABASE_NAME = "business.db"


# ============================================================
# Database Connection
# ============================================================

def get_connection():
    """
    Create and return a connection to the SQLite database.
    """

    return sqlite3.connect(DATABASE_NAME)


# ============================================================
# Database Schema
# ============================================================

def create_tables():
    """
    Create the products and special_discounts tables.
    """

    connection = get_connection()
    cursor = connection.cursor()

    # --------------------------------------------------------
    # Products Table
    # --------------------------------------------------------

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            base_price REAL NOT NULL CHECK (base_price >= 0),
            stock INTEGER NOT NULL CHECK (stock >= 0),
            max_base_discount REAL NOT NULL
                CHECK (
                    max_base_discount >= 0
                    AND max_base_discount <= 100
                )
        )
        """
    )

    # --------------------------------------------------------
    # Special Discounts Table
    # --------------------------------------------------------

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS special_discounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_name TEXT NOT NULL,
            product_id INTEGER NOT NULL,
            discount_percent REAL NOT NULL
                CHECK (
                    discount_percent >= 0
                    AND discount_percent <= 100
                ),
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,

            FOREIGN KEY (product_id)
                REFERENCES products(id)
        )
        """
    )

    connection.commit()
    connection.close()


# ============================================================
# Seed Product Data
# ============================================================

def seed_products():
    """
    Insert initial product data into the products table.

    INSERT OR IGNORE prevents duplicate records when the
    script is executed multiple times.
    """

    products = [
        (
            1,
            "Gaming Laptop",
            80000.00,
            15,
            10.0
        ),
        (
            2,
            "Wireless Headphones",
            5000.00,
            50,
            15.0
        ),
        (
            3,
            "Mechanical Keyboard",
            3500.00,
            30,
            20.0
        ),
        (
            4,
            "4K Monitor",
            30000.00,
            10,
            12.0
        ),
        (
            5,
            "Wireless Mouse",
            1500.00,
            100,
            25.0
        )
    ]

    connection = get_connection()
    cursor = connection.cursor()

    cursor.executemany(
        """
        INSERT OR IGNORE INTO products (
            id,
            name,
            base_price,
            stock,
            max_base_discount
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        products
    )

    connection.commit()
    connection.close()


# ============================================================
# Seed Special Discount Data
# ============================================================

def seed_special_discounts():
    """
    Insert promotional discount data.

    Dates are stored in ISO format:
    YYYY-MM-DD

    This makes date comparisons reliable in SQLite.
    """

    special_discounts = [
        (
            "Summer Sale",
            1,
            15.0,
            "2026-06-01",
            "2026-08-31"
        ),
        (
            "Summer Sale",
            2,
            10.0,
            "2026-06-01",
            "2026-08-31"
        ),
        (
            "Back to College Sale",
            3,
            12.0,
            "2026-07-01",
            "2026-08-31"
        ),
        (
            "Monitor Week",
            4,
            8.0,
            "2026-07-15",
            "2026-07-31"
        )
    ]

    connection = get_connection()
    cursor = connection.cursor()

    cursor.executemany(
        """
        INSERT INTO special_discounts (
            event_name,
            product_id,
            discount_percent,
            start_date,
            end_date
        )
        SELECT ?, ?, ?, ?, ?
        WHERE NOT EXISTS (
            SELECT 1
            FROM special_discounts
            WHERE event_name = ?
              AND product_id = ?
              AND start_date = ?
              AND end_date = ?
        )
        """,
        [
            (
                event_name,
                product_id,
                discount_percent,
                start_date,
                end_date,
                event_name,
                product_id,
                start_date,
                end_date
            )
            for (
                event_name,
                product_id,
                discount_percent,
                start_date,
                end_date
            ) in special_discounts
        ]
    )

    connection.commit()
    connection.close()


# ============================================================
# Database Initialization
# ============================================================

def initialize_database():
    """
    Create database tables and insert seed data.
    """

    create_tables()
    seed_products()
    seed_special_discounts()


# ============================================================
# Utility: Display Database Contents
# ============================================================

def display_database():
    """
    Display all products and special discounts.

    This function is mainly useful for verifying that the
    database was created correctly.
    """

    connection = get_connection()
    cursor = connection.cursor()

    # --------------------------------------------------------
    # Display Products
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PRODUCTS")
    print("=" * 60)

    cursor.execute(
        """
        SELECT
            id,
            name,
            base_price,
            stock,
            max_base_discount
        FROM products
        ORDER BY id
        """
    )

    products = cursor.fetchall()

    for product in products:
        print(
            f"ID: {product[0]} | "
            f"Name: {product[1]} | "
            f"Price: ₹{product[2]:,.2f} | "
            f"Stock: {product[3]} | "
            f"Max Discount: {product[4]}%"
        )

    # --------------------------------------------------------
    # Display Special Discounts
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("SPECIAL DISCOUNTS")
    print("=" * 60)

    cursor.execute(
        """
        SELECT
            sd.event_name,
            p.name,
            sd.discount_percent,
            sd.start_date,
            sd.end_date
        FROM special_discounts sd
        JOIN products p
            ON sd.product_id = p.id
        ORDER BY sd.start_date
        """
    )

    discounts = cursor.fetchall()

    for discount in discounts:
        print(
            f"Event: {discount[0]} | "
            f"Product: {discount[1]} | "
            f"Discount: {discount[2]}% | "
            f"From: {discount[3]} | "
            f"To: {discount[4]}"
        )

    connection.close()


# ============================================================
# Main Entry Point
# ============================================================

if __name__ == "__main__":

    print("Initializing e-commerce business database...")

    initialize_database()

    print("Database initialization completed successfully.")

    display_database()

    print("\nDatabase file created:")
    print(Path(DATABASE_NAME).absolute())
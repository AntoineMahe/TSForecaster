#!/usr/bin/env python3
"""
Test database connection from Docker container.
This script verifies that the forcast container can connect to the timeseriesdb postgres.
"""

import sys
import logging
from database.dbmanager import DBManager, get_available_products

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_database_connection():
    """Test database connection and list available products."""
    try:
        logger.info("Attempting to connect to database...")

        with DBManager() as db:
            logger.info("Successfully connected to database!")

            # Get available products
            products = get_available_products(db)

            if products:
                logger.info(f"Found {len(products)} products:")
                for product, granularities in products.items():
                    logger.info(f"  - {product}: {', '.join(granularities)}")
            else:
                logger.warning("No products found in database")

            return True

    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_database_connection()
    sys.exit(0 if success else 1)

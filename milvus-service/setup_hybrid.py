from app.database import client

from app.hybrid_ingestion import (
    initialize_hybrid_collection,
    ingest_sample_documents
)


def main():

    try:

        initialize_hybrid_collection()

        ingest_sample_documents()

        print("\nAvailable collections:")

        print(client.list_collections())

        print("\nCollection statistics:")

        print(
            client.get_collection_stats(
                collection_name="hybrid_document_chunks"
            )
        )

    finally:

        client.close()


if __name__ == "__main__":
    main()

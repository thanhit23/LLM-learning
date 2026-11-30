# Backend Development Guide

## Authentication

JWT stands for JSON Web Token. It is a compact format used to transmit claims between parties. A JWT consists of three parts: Header, Payload and Signature.

The server generates an access token after successful authentication. The client sends this token in the Authorization header when requesting protected resources.

The server must verify the token signature, expiration time, issuer and audience before granting access. Refresh tokens can be used to obtain new access tokens without requiring the user to log in again.

## Database

PostgreSQL is a relational database management system. It supports transactions, foreign keys, indexes and complex SQL queries.

Database indexes improve query performance by reducing the amount of data that needs to be scanned. However, indexes also consume storage and increase the cost of write operations.

## Caching

Redis is an in-memory data store commonly used for caching, session management and distributed locks.

Cache-aside is a strategy where the application checks the cache before querying the database. If the requested data is not available, the application retrieves it from the database and updates the cache.

## Deployment

Docker packages applications and their dependencies into containers. Docker Compose allows developers to define and run multiple services using a YAML configuration file.

Environment variables should be used to configure applications without hardcoding sensitive credentials into the source code.


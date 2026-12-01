
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.mcp_client.client import BakeryMCPClient
from app.observability.tracing import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application startup and shutdown.
    """

    # Initialize centralized logging.
    logger = setup_logging()

    logger.info("Starting Bakery AI Service...")

    mcp_client = BakeryMCPClient()

    try:
        logger.info("Connecting to MCP Server...")

        await mcp_client.connect()

        app.state.mcp_client = mcp_client

        logger.info("MCP Client connected successfully!")

        yield

    except Exception:
        logger.exception("Application lifespan failed.")
        raise

    finally:
        logger.info("Shutting down Bakery AI Service...")

        try:
            await mcp_client.disconnect()
            logger.info("MCP Client disconnected successfully.")

        except Exception:
            logger.exception("Failed to disconnect MCP Client.")


app = FastAPI(
    title="Bakery AI Service",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(chat_router)


@app.get("/")
def root():
    return {
        "service": "bakery-ai-service",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "ok"}

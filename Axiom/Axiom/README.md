# Axiom

An autonomous AI agent system for data analysis and machine learning workflows.

## Setup

### Prerequisites

- Docker and Docker Compose
- Google Gemini API key

### Environment Setup

1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your Google Gemini API key:
   ```
   GEMINI_API_KEY=your_actual_api_key_here
   ```

### Running with Docker Compose

1. Build and start the services:
   ```bash
   docker-compose up --build
   ```

2. Or run in detached mode:
   ```bash
   docker-compose up -d --build
   ```

3. View logs:
   ```bash
   docker-compose logs -f axiom
   ```

4. Stop the services:
   ```bash
   docker-compose down
   ```

### Services

- **axiom**: The main Python application
- **redis**: Redis database for persistent memory storage

### Memory Store

The application uses Redis for persistent state management through the `RedisMemoryStore` class. Key features:

- Key-value storage with optional TTL
- Hash operations for structured data
- JSON serialization for complex objects
- Global singleton instance for easy access

### Development

For local development without Docker:

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Make sure Redis is running locally, or set `REDIS_URL` in `.env`

3. Run the application:
   ```bash
   python main.py
   ```

### Configuration

The application is configured via `config.yaml`. Key settings include:

- LLM provider and model
- Temperature and token limits
- API keys (loaded from environment)
- Guardrails and iteration limits
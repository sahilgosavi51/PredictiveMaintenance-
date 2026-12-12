import argparse
import json
import logging
import time
import httpx
from kafka import KafkaConsumer, KafkaProducer
from src.config import get_settings
from src.streaming.simulator import TelemetrySimulator


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("kafka_worker")


def run_producer() -> None:
    settings = get_settings()
    simulator = TelemetrySimulator()

    producer = KafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8"),
        acks="all",
        retries=3,
    )
    logger.info("Kafka producer connected to %s (topic=%s)", settings.kafka_bootstrap_servers, settings.kafka_topic)

    try:
        while True:
            for payload, _mode in simulator.next_batch():
                data = payload.model_dump(mode="json")
                producer.send(settings.kafka_topic, key=payload.machine_id, value=data)
            producer.flush()
            time.sleep(settings.stream_interval_seconds)
    finally:
        producer.close()


def run_consumer(api_ingest_url: str) -> None:
    settings = get_settings()
    consumer = KafkaConsumer(
        settings.kafka_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
        group_id=settings.kafka_group_id,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
    )
    logger.info("Kafka consumer subscribed to %s -> forwarding to %s", settings.kafka_topic, api_ingest_url)

    with httpx.Client(timeout=5.0) as client:
        for message in consumer:
            payload = message.value
            try:
                resp = client.post(api_ingest_url, json=payload)
                resp.raise_for_status()
            except Exception as exc:
                logger.warning("Failed forwarding Kafka event for %s: %s", payload.get("machine_id"), exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka telemetry producer/consumer worker.")
    parser.add_argument("--role", choices=["producer", "consumer"], required=True)
    parser.add_argument(
        "--api-url",
        default="http://api:8000/api/telemetry",
        help="Target FastAPI telemetry ingestion endpoint for consumer role.",
    )
    args = parser.parse_args()

    if args.role == "producer":
        run_producer()
    else:
        run_consumer(args.api_url)


if __name__ == "__main__":
    main()

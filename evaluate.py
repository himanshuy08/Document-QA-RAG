
import json
import time
import requests

API_URL = "http://localhost:8000/query"


QA_PAIRS = [
    {
        "question": "What is a process?",
        "expected_keywords": ["program", "execution", "process", "memory"]
    },
    {
        "question": "What are the states of a process?",
        "expected_keywords": ["new", "ready", "running", "waiting", "terminated"]
    },
    {
        "question": "What is a context switch?",
        "expected_keywords": ["context", "switch", "CPU", "state", "save"]
    },
    {
        "question": "What is the difference between process and thread?",
        "expected_keywords": ["thread", "process", "memory", "share", "lightweight"]
    },
    {
        "question": "What are the four necessary conditions for deadlock?",
        "expected_keywords": ["mutual exclusion", "hold", "wait", "preemption", "circular"]
    },
    {
        "question": "What is virtual memory?",
        "expected_keywords": ["virtual", "memory", "paging", "physical", "address"]
    },
    {
        "question": "What is paging in memory management?",
        "expected_keywords": ["page", "frame", "physical", "logical", "table"]
    },
    {
        "question": "What is thrashing?",
        "expected_keywords": ["thrashing", "page", "fault", "swap", "CPU"]
    },
    {
        "question": "What is the banker's algorithm?",
        "expected_keywords": ["banker", "deadlock", "safe", "resource", "allocation"]
    },
    {
        "question": "What is a semaphore?",
        "expected_keywords": ["semaphore", "wait", "signal", "synchronization", "mutex"]
    },
    {
        "question": "What is the critical section problem?",
        "expected_keywords": ["critical", "section", "mutual exclusion", "progress", "bounded"]
    },
    {
        "question": "What is round robin scheduling?",
        "expected_keywords": ["round robin", "time quantum", "scheduling", "preemptive"]
    },
    {
        "question": "What is the difference between preemptive and non-preemptive scheduling?",
        "expected_keywords": ["preemptive", "non-preemptive", "CPU", "interrupt", "scheduling"]
    },
    {
        "question": "What is a page fault?",
        "expected_keywords": ["page fault", "memory", "disk", "virtual", "frame"]
    },
    {
        "question": "What is the FIFO page replacement algorithm?",
        "expected_keywords": ["FIFO", "first in", "first out", "page", "replacement"]
    },
    {
        "question": "What is the LRU page replacement algorithm?",
        "expected_keywords": ["LRU", "least recently used", "page", "replacement"]
    },
    {
        "question": "What is fragmentation?",
        "expected_keywords": ["fragmentation", "internal", "external", "memory", "hole"]
    },
    {
        "question": "What is a mutex?",
        "expected_keywords": ["mutex", "lock", "mutual exclusion", "thread", "binary"]
    },
    {
        "question": "What is CPU scheduling?",
        "expected_keywords": ["CPU", "scheduling", "process", "queue", "dispatcher"]
    },
    {
        "question": "What is the producer consumer problem?",
        "expected_keywords": ["producer", "consumer", "buffer", "synchronization", "semaphore"]
    },
    {
        "question": "What is segmentation in memory management?",
        "expected_keywords": ["segment", "segmentation", "memory", "logical", "base"]
    },
    {
        "question": "What is a system call?",
        "expected_keywords": ["system call", "kernel", "user", "mode", "interface"]
    },
    {
        "question": "What is spooling?",
        "expected_keywords": ["spool", "buffer", "disk", "print", "job"]
    },
    {
        "question": "What is the dining philosophers problem?",
        "expected_keywords": ["dining", "philosopher", "deadlock", "fork", "synchronization"]
    },
    {
        "question": "What is demand paging?",
        "expected_keywords": ["demand", "paging", "page fault", "lazy", "swap"]
    },
]

def precision_at_k(sources: list, expected_keywords: list, k: int = 3) -> float:
    """Check how many of top-k retrieved chunks contain at least one expected keyword."""
    hits = 0
    for src in sources[:k]:
        content_lower = src["content"].lower()
        if any(kw.lower() in content_lower for kw in expected_keywords):
            hits += 1
    return hits / min(k, len(sources)) if sources else 0.0


def run_evaluation():
    print("=== RAG Evaluation ===\n")
    results = []
    total_latency = 0

    for i, qa in enumerate(QA_PAIRS):
        response = requests.post(API_URL, json={"question": qa["question"]})
        if response.status_code != 200:
            print(f"[{i+1}] ERROR: {response.status_code}")
            continue

        data = response.json()
        p_at_3 = precision_at_k(data["sources"], qa["expected_keywords"], k=3)
        total_latency += data["latency_ms"]

        results.append({
            "question": qa["question"],
            "precision@3": p_at_3,
            "latency_ms": data["latency_ms"]
        })

        print(f"[{i+1}] Q: {qa['question'][:60]}")
        print(f"     Precision@3: {p_at_3:.2f} | Latency: {data['latency_ms']}ms\n")

    # Summary metrics
    if results:
        avg_precision = sum(r["precision@3"] for r in results) / len(results)
        avg_latency = total_latency / len(results)

        print("=" * 40)
        print(f"Questions evaluated : {len(results)}")
        print(f"Avg Precision@3     : {avg_precision:.2f}")
        print(f"Avg Latency         : {avg_latency:.1f}ms")
        print("=" * 40)

        # Save results
        with open("eval_results.json", "w") as f:
            json.dump({
                "summary": {
                    "total_questions": len(results),
                    "avg_precision_at_3": round(avg_precision, 4),
                    "avg_latency_ms": round(avg_latency, 1)
                },
                "per_question": results
            }, f, indent=2)
        print("\nResults saved to eval_results.json")
        print("\n--- Resume bullet point ---")
        print(f"Achieved Precision@3 of {avg_precision:.2f} on {len(results)}-pair manual eval set; avg query latency {avg_latency:.0f}ms")


if __name__ == "__main__":
    run_evaluation()
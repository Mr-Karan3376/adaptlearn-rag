from pathlib import Path
from rag_engine.document_parser import parse_curriculum_document
from rag_engine.vector_store import HybridVectorStore

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "sample_notes"

SAMPLE_FILES = {
    "AI_and_ML_Notes.txt": (
        "Artificial Intelligence & ML",
        """UNIT 1: Search Algorithms and Intelligent Agents

Topic: Intelligent Agents and PEAS Framework
An intelligent agent perceives its environment through sensors and acts upon that environment through actuators. A rational agent chooses actions that maximize its expected performance measure given its percept sequence and built-in knowledge. The PEAS framework specifies the task environment using four components: Performance measure, Environment, Actuators, and Sensors. For example, an autonomous taxi has safety and speed as performance measures, roads and traffic as the environment, steering and brakes as actuators, and cameras and LiDAR as sensors.

Topic: Uninformed Search Strategies (BFS and DFS)
Uninformed search algorithms have no domain-specific heuristic knowledge about goal distance. Breadth-First Search (BFS) expands the shallowest unexpanded node using a First-In-First-Out (FIFO) queue. BFS is complete and optimal when all step costs are identical, with time and space complexity O(b^d), where b is the branching factor and d is the solution depth. Depth-First Search (DFS) expands the deepest node first using a Last-In-First-Out (LIFO) stack. DFS uses linear memory O(bm), where m is maximum depth, but it is neither optimal nor complete in infinite-depth search spaces.

Topic: Informed Search and A-Star Algorithm
Informed search uses a heuristic function h(n) to estimate the cheapest cost from node n to a goal state. Best-First Search selects the node that appears most promising according to an evaluation function. The A-Star (A*) algorithm combines the exact path cost from the start node g(n) and the estimated remaining cost h(n) as f(n) = g(n) + h(n). A* is guaranteed to be both complete and optimal if the heuristic h(n) is admissible, meaning it never overestimates the true minimum cost to reach the goal.

UNIT 2: Machine Learning and Retrieval-Augmented Generation

Topic: Supervised vs Unsupervised Learning
Supervised learning trains predictive models on labeled datasets containing input-output pairs to solve classification or regression tasks. Common supervised algorithms include Linear Regression, Logistic Regression, Support Vector Machines, Decision Trees, and Random Forests. Unsupervised learning works on unlabeled data to discover hidden patterns, clusters, or compressed representations using algorithms such as K-Means Clustering, Hierarchical Clustering, and Principal Component Analysis (PCA).

Topic: Overfitting, Underfitting, and Bias-Variance Tradeoff
Overfitting occurs when a model memorizes random noise in the training dataset rather than learning generalizable patterns, resulting in very low training error but high test error (high variance). Underfitting occurs when a model is too simple to capture the underlying structure of the data, causing high error on both training and test sets (high bias). Engineers reduce overfitting using L1 Lasso or L2 Ridge regularization, k-fold cross-validation, dropout in neural networks, early stopping, and collecting more training data.

Topic: Retrieval-Augmented Generation (RAG)
Retrieval-Augmented Generation (RAG) enhances Large Language Models by connecting them to an external knowledge base such as textbooks or lecture notes. During indexing, study documents are split into overlapping text chunks, converted into vector representations, and stored in a retriever index. At query time, the retriever fetches the top-k most relevant chunks and supplies them as grounded context to the LLM prompt. RAG dramatically reduces hallucinations, keeps answers aligned with the student's exact syllabus, and provides verifiable source citations without retraining the model.
""",
    ),
    "DBMS_Core_Notes.txt": (
        "Database Management Systems",
        """UNIT 1: Relational Model and Keys

Topic: Candidate, Primary, and Foreign Keys
In a relational database, a super key is any set of attributes that uniquely identifies each tuple in a relation. A candidate key is a minimal super key containing no redundant attributes. One candidate key is selected by the database designer as the primary key, which cannot accept NULL values and uniquely identifies every row. Remaining candidate keys are called alternate keys. A foreign key is an attribute in one table that references the primary key of another table to enforce referential integrity between related entities.

Topic: SQL Commands (DROP, DELETE, and TRUNCATE)
SQL separates data manipulation and schema operations across distinct commands. DELETE is a Data Manipulation Language (DML) command that removes specific rows matching a WHERE condition, logs each deletion so it can be rolled back inside a transaction, and preserves the table structure. TRUNCATE is a Data Definition Language (DDL) command that quickly removes all rows from a table without scanning row by row and resets identity counters, while keeping the table schema intact. DROP is a DDL command that permanently deletes both the table data and its entire schema definition from the database.

Topic: Database Normalization (1NF, 2NF, 3NF, BCNF)
Normalization systematically decomposes database tables to eliminate data redundancy and prevent insertion, update, and deletion anomalies. First Normal Form (1NF) requires atomic column values with no repeating groups. Second Normal Form (2NF) removes partial dependencies so every non-prime attribute depends on the full composite primary key. Third Normal Form (3NF) removes transitive dependencies between non-key attributes. Boyce-Codd Normal Form (BCNF) strengthens 3NF by requiring that for every non-trivial functional dependency X -> Y, X must be a super key.

UNIT 2: Transactions, Indexing, and Concurrency

Topic: ACID Properties of Transactions
Database transactions guarantee reliability through four ACID properties. Atomicity ensures an all-or-nothing execution so partial updates are rolled back on failure. Consistency ensures every completed transaction transitions the database from one valid state to another while honoring all constraints. Isolation prevents concurrent transactions from interfering with each other's intermediate results. Durability guarantees that once a transaction is committed, its changes survive power loss or system crashes via write-ahead logging.

Topic: B-Tree and B+ Tree Indexing
Database indexes accelerate SELECT queries by avoiding full table scans. A B+ Tree is a balanced multi-way search tree widely used in relational databases like MySQL InnoDB and PostgreSQL. In a B+ Tree, internal nodes store only routing keys while all data pointers reside in the leaf nodes, and leaf nodes are linked sequentially in a doubly linked list. This structure provides O(log n) point lookups and fast sequential range queries.

Topic: Concurrency Control and Deadlocks
When multiple transactions access shared rows concurrently, problems such as dirty reads, non-repeatable reads, and phantom reads can occur. Two-Phase Locking (2PL) ensures serializability by dividing execution into a growing phase (acquiring locks) and a shrinking phase (releasing locks). A deadlock arises when two or more transactions wait cyclically for locks held by each other. Databases resolve deadlocks using wait-for graph detection and victim rollback, or prevention protocols such as Wait-Die and Wound-Wait.
""",
    ),
}


def seed_sample_files() -> list[tuple[str, Path]]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, (subject, content) in SAMPLE_FILES.items():
        path = SAMPLE_DIR / filename
        path.write_text(content.strip() + "\n", encoding="utf-8")
        written.append((subject, path))
    return written


if __name__ == "__main__":
    written = seed_sample_files()
    store = HybridVectorStore()
    all_chunks = []

    for doc_id, (subject, path) in enumerate(written, start=1):
        chunks = parse_curriculum_document(path, subject=subject)
        for ch in chunks:
            ch["doc_id"] = doc_id
        all_chunks.extend(chunks)
        print(f"Parsed {path.name:22s} | Subject: {subject:28s} | Chunks: {len(chunks)}")

    total = store.rebuild_from_chunks(all_chunks)
    print(f"\nIndexed {total} total chunks -> saved to {store.index_path}")

    print("\n--- Syllabus Hierarchy ---")
    for subj, units in store.get_syllabus_tree().items():
        print(f"  Subject: {subj}")
        for u, topics in units.items():
            print(f"    - {u}: {len(topics)} topics")

    print("\n--- Hybrid RAG Retrieval Verification ---")
    test_queries = [
        ("What is the difference between BFS and DFS?", "Artificial Intelligence & ML"),
        ("How does RAG prevent LLM hallucinations?", "Artificial Intelligence & ML"),
        ("Difference between DELETE, TRUNCATE, and DROP in SQL?", "Database Management Systems"),
        ("Why do databases prefer B+ Trees for range queries?", "Database Management Systems"),
    ]
    for q, subj in test_queries:
        hits = store.search(q, top_k=2, subject=subj)
        top = hits[0]
        print(f"  Q: {q}")
        print(f"     -> [{top['score']:.3f}] {top['unit']} | {top['topic']}")
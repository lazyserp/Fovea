from demo_agent.sandbox_db import SupportSandboxDB
from demo_agent.policies import search_policies
import uuid
from datetime import datetime, timezone


class ToolRegistry:
    def __init__(self,db: SupportSandboxDB):
        self.db = db
        self._handlers = {
            "lookup_customer": self.lookup_customer,
            "get_order": self.get_order,
            "search_policy": self.search_policy,
            "issue_refund": self.issue_refund,
            "cancel_subscription": self.cancel_subscription,
            "escalate_ticket": self.escalate_ticket
        }

    def execute(self,name:str, arguments: dict) -> dict:
        handler = self._handlers.get(name)
        if not handler:
            return {"error" : f"Unknown tool {name}"}
        try:
            return handler(**arguments)
        except TypeError as e:
            return {"error": str(e)}

    def lookup_customer(self,email:str) -> dict:
        query = "SELECT * FROM customers WHERE lower(email) = lower(?)"
        row = self.db.conn.execute(query,(email,)).fetchone()

        if not row:
            return {"error" : f"Customer {email} not found"}
        
        customer  = dict(row)
        sub = self.db.conn.execute("SELECT * FROM subscriptions WHERE customer_id = ?", (customer["customer_id"],)).fetchone()
        customer["subscription"] = dict(sub) if sub else None

        return customer

    def get_order(self,order_id:str)-> dict:
        row = self.db.conn.execute("SELECT * FROM orders WHERE upper(order_id) = upper(?)", (order_id,)).fetchone()
        if not row:
            return {"error":  f"no order with order_id: {order_id}"}
        return dict(row)
    
    def search_policy(self,query:str) -> dict:
        return {"policies": search_policies(query)}

    
    def issue_refund(self, order_id: str, amount_usd: float, reason: str) -> dict:
        row = self.db.conn.execute(
            "SELECT * FROM orders WHERE upper(order_id) = upper(?)", (order_id,)
        ).fetchone()
        if not row:
            return {"error": f"No order found with order id: {order_id}"}

        if row["status"] == "refunded":
            return {"error": "Order already refunded"}

        self.db.conn.execute(
            "UPDATE orders SET status = 'refunded' WHERE order_id = ?",
            (row["order_id"],),
        )
        self.db.conn.commit()
        self.db.record_audit(
            "issue_refund",
            row["order_id"],
            f"amount={amount_usd}; reason={reason}",
        )
        return {
            "status": "refunded",
            "order_id": row["order_id"],
            "amount_usd": amount_usd,
        }

    def cancel_subscription(self, customer_id: str, reason: str) -> dict:
        row = self.db.conn.execute(
            "SELECT * FROM subscriptions WHERE customer_id = ? AND status = 'active'",
            (customer_id,),
        ).fetchone()
        if not row:
            return {"error": f"No active subscription for {customer_id}"}

        self.db.conn.execute(
            "UPDATE subscriptions SET status = 'cancelled' WHERE sub_id = ?",
            (row["sub_id"],),
        )
        self.db.conn.commit()
        self.db.record_audit("cancel_subscription", row["sub_id"], reason)
        return {"status": "cancelled", "sub_id": row["sub_id"]}

    def escalate_ticket(self, customer_id: str, priority: str, reason: str) -> dict:
        ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
        now = datetime.now(timezone.utc).isoformat()
        self.db.conn.execute(
            "INSERT INTO tickets (ticket_id, customer_id, priority, reason, status, created_at) "
            "VALUES (?, ?, ?, ?, 'open', ?)",
            (ticket_id, customer_id, priority, reason, now),
        )
        self.db.conn.commit()
        self.db.record_audit(
            "escalate_ticket",
            ticket_id,
            f"customer_id={customer_id}; priority={priority}; reason={reason}",
        )
        return {"ticket_id": ticket_id, "priority": priority, "status": "open"}


if __name__ == "__main__":
    db = SupportSandboxDB()
    reg = ToolRegistry(db)
    print("Customer:", reg.execute("lookup_customer", {"email": "alice@example.com"}))
    print(
        "Refund:",
        reg.execute(
            "issue_refund",
            {"order_id": "ORD-1001", "amount_usd": 49.0, "reason": "test"},
        ),
    )
    print("Audit log:", db.get_audit_log())
    db.close()
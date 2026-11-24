from fastmcp import FastMCP

mcp = FastMCP("Fake payments server")

payments = {
    "pay_101": {
        "customer_id": "C101",
        "amount": 250,
        "currency": "USD",
        "status": "succeeded"
    },
    "pay_102": {
        "customer_id": "C101",
        "amount": 100,
        "currency": "USD",
        "status": "failed"
    },
    "pay_103": {
        "customer_id": "C102",
        "amount": 500,
        "currency": "USD",
        "status": "succeeded"
    }
}

@mcp.tool
def get_payment(payment_id: str):

    if payments.get(payment_id) is None:
        return {
             "error": "Payment not found"
        }
    else:
        return {"payment_id": payment_id, **payments.get(payment_id)}


@mcp.tool
def get_payments_list(customer_id: str) -> list[dict]:
        return [{"payment_id": payment_id, **payment} for payment_id, payment in payments.items() if payment.get("customer_id")==customer_id]

@mcp.tool
def refund_payment(payment_id: str):
    # Look up the payment dict; None means the ID does not exist
    payment = payments.get(payment_id)
    if payment is None:
        print(f"[refund] {payment_id} not found")
        return {"error": "Payment not found"}

    # Changes the in-memory data (no database), so it resets on restart
    payment["status"] = "refunded"
    print(f"[refund] {payment_id} marked as refunded")
    return {"payment_id": payment_id, **payment}

if __name__ == "__main__":
    # Start the MCP server on this Mac only, using Streamable HTTP
    mcp.run(transport="http", host="127.0.0.1", port=8000)
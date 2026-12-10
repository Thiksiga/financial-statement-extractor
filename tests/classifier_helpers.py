"""The small PL/BS template catalogue used by the classifier and service tests."""
from __future__ import annotations

from fsx.core.types import Template

_PL = [("PL_1", "Total Sales", "All income of the company: revenue from sales plus any other income"),
       ("PL_2", "Cost of Sales", "Direct cost of the goods or services sold, when shown as one combined line"),
       ("PL_3", "Wages and Salaries", "Cost of employees: wages, salaries, superannuation and other staff benefits"),
       ("PL_4", "Raw Material not in Cost of Sales", "Raw materials and consumables used, when shown as a separate line"),
       ("PL_5", "Depreciation", "Wear and tear charged on physical assets such as plant and equipment"),
       ("PL_6", "Other Expenses", "Operating expenses that do not fit any other ID, such as selling, admin and audit costs"),
       ("PL_7", "Interest on Borrowings", "Interest paid on loans and other borrowings"),
       ("PL_8", "Income Tax", "Tax charged on the company's profit for the year")]
_BS = [("BS_1", "Cash and Cash Equivalents", "Cash in hand and at bank, plus deposits that can be turned into cash quickly"),
       ("BS_2", "Trade Receivables", "Money owed to the company by customers for goods or services sold"),
       ("BS_3", "Plant and Machinery", "Machinery and equipment the company owns and uses to run the business"),
       ("BS_4", "Goodwill", "Extra amount paid when buying another business, above the value of its net assets"),
       ("BS_5", "Trade Payables", "Money the company owes to its suppliers"),
       ("BS_6", "Bank Liabilities (Current)", "Bank overdrafts and bank loans due within the next 12 months"),
       ("BS_7", "Share Capital", "Money shareholders have put into the company in exchange for shares"),
       ("BS_8", "Retained Earnings", "Profits kept in the company over the years (or losses built up)")]


def catalogue(table: str) -> list[Template]:
    rows = _PL if table == "PL" else _BS
    return [Template(template_id=i, statement_type=table, name=n, description=d) for i, n, d in rows]

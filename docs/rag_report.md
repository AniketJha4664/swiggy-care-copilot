## 5. Hallucination Check (12 In-Scope + 3 Out-of-Scope Queries)

- **Chosen `MIN_SCORE`:** `0.2`
- **Evidence:** The highest top-1 cosine similarity among the 3 out-of-scope queries was `0.1381` ("Recommend a good laptop under 60000 rupees"), while the 12 in-scope queries scored between `0.2763` and `0.6623`. Setting `MIN_SCORE = 0.2` sits cleanly in the gap between `0.1381` and `0.2763`, refusing all 3 out-of-scope queries while refusing `0/12` in-scope queries.
- **Results:**
  - In-scope queries returning the correct policy ID: `10/12`
  - In-scope queries wrongly refused by `MIN_SCORE`: `0/12`
  - Out-of-scope queries correctly refused (`No policy found for this question.`): `3/3`

| # | Query | Expected | Top-1 Score | Cited / Result | Match |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | 0.4460 | P04 | No |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | 0.5340 | [P02] | Yes |
| 3 | They forgot to include my raita | P03 | 0.3080 | [P03] | Yes |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | 0.2763 | [P04] | Yes |
| 5 | Amount debited from my UPI but the order did not go through | P05 | 0.5190 | [P05] | Yes |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | 0.5507 | [P06] | Yes |
| 7 | I changed my mind right after placing the order, any charge? | P07 | 0.4088 | [P07] | Yes |
| 8 | Can I use two coupons together? | P08 | 0.4246 | [P08] | Yes |
| 9 | I got a new SIM and need to update my registered number | P09 | 0.4905 | [P09] | Yes |
| 10 | The app freezes whenever I open the cart | P10 | 0.5306 | [P10] | Yes |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | 0.6623 | [P11] | Yes |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | 0.3322 | P03 | No |
| 13 | What is the capital of Australia? | REFUSE | 0.0207 | REFUSED | Yes |
| 14 | Recommend a good laptop under 60000 rupees | REFUSE | 0.1381 | REFUSED | Yes |
| 15 | How do I invest in mutual funds? | REFUSE | 0.0462 | REFUSED | Yes |

## 6. RAG versus Fine-Tuning
Retrieval-Augmented Generation (RAG) is the right architecture for a care policy handbook because operational rules—such as late-delivery thresholds (30 and 60 minutes), compensation amounts, or Cash on Delivery caps—change frequently. With RAG, updating a policy only requires editing `policies.md` and re-embedding 12 chunks in seconds, whereas fine-tuning would require curating new training pairs, retraining weights, and re-validating the model every time a number changes. Retrieval also grounds every answer in an explicit source chunk, making citations auditable and minimizing hallucinations when a question falls outside the handbook. By contrast, a trained supervised model is the better tool for **refund-risk prediction** or **ticket routing**. Predicting refund probability from numeric order features (delay, rating, distance, customer tenure) requires learning statistical patterns and feature interactions across thousands of historical orders—something retrieval over text cannot compute.
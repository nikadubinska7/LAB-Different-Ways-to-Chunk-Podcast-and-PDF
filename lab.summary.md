# Lab Summary

## Final Recommendations

For the **Trustworthy AI PDF**, the recommended strategy is **recursive character chunking** with a chunk size of around **1000–2000 characters** and **100–200 characters of overlap**. This works best because the PDF has a structured format with headings, sections, paragraphs, and lists, and recursive splitting is better at preserving these boundaries than simple fixed-size chunking.

For the **podcast transcript**, the recommended strategy is also **recursive character chunking**, with around **1000 characters** and **200 characters of overlap**. This setting preserves conversational flow better than fixed-size chunking and avoids cutting ideas too abruptly between chunks.

## Main Trade-offs

**Fixed-size chunking** was useful as a simple baseline, but it often broke sentences, paragraphs, and meaning. **Token-based chunking** was useful for controlling LLM context size because RAG systems depend on token limits, but it still sometimes split text mid-thought. **Semantic chunking** showed potential for meaning-based boundaries, but the tested threshold created many very small chunks, especially for the podcast, so it would need tuning before being useful in production.

## Conclusion

Overall, **recursive character chunking** gave the best balance between structure preservation, readability, and practical implementation for both the PDF and podcast transcript. Token-based chunking remains useful when strict LLM context control is required, while semantic chunking should be treated as an advanced option that needs additional tuning.
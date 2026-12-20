# Manhwa Translator

Translates and draws translations onto manhwa chapters

## Ideas for future improvement

- Different bubble types have different fonts; emphasized text should have different styling (e.g. bold, italic) -> clustering model
- Add backward context in translations; the first few translated bubbles in a chapter could be inaccurate since they don't have context from the previous chapter
- Finetune better bubble segmentation model:
    - Do not include stems in detection
    - Add more outer margin in segments so drawing doesn't cover bubble outlines

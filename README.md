Manhwa Translator

Rough implementation plan:

1. Download images from the browser, ensure they're sequentially ordered
2. For each image, use bubble-detecting OCR model to crop all text bubbles. Only includes bubbles with confidence >= 0.7 and ensure they're ordered top-to-bottom.
    a. Save box crops locally and name them so they're ordered properly
    b. Save polygon crops locally as well, using the same naming convention so they're ordered correctly
    c. Save polygon coordinates in memory (also record the original image it's associated with)
3. Run VLM on each crop -> extract text to a raw, untranslated file. Ensure each bubble's text is separated with 2 newlines.
4. Run LLM translator with whole file as context -> output translated file
5. Iterate through the original images in order, for each:
    a. Find all text polygons for that image. Draw their translated text over the original text, then draw the translated polygon crop back onto the original image
    b. Repeat (a) until all the text polygons from the image have been draw over
    c. Save this "translated" image to a folder that contains the final outputs

Notes:

- Text orientation, e.g. some text bubbles are slanted
- Different bubble types have different fonts; emphasized text should have different styling (e.g. bold, italic)
- Special effects in bubbles that aren't text; instruct VLM to only parse text
- Font: Anime Ace
- To determine font size, default to some value, and if it's too big, search the largest value less than that default that works

Manhwa Translator

Implementation plan:

1. Given a list of URLs, download each one (possibly in parallel) into a list of in-memory BytesIO objects. The order is determined by the order of the URLs given
2. For each image, run a new `parse_bubbles` function that essentially operates like `patch_panel` but instead of actually patching the image, it returns a dictionary containing:
    a. A list of every parsed bubble text
    b. A list of `Panel` objects that each contain a list of `Segment` objects, each containing an image segment and a list of every bubble crop contained in that segment (the same shape returned from the current `crop_bubbles`)
3. Join together every line of text returned from step 2 into a single string using "\n\n" as a delimiter. Put that joined text into the placeholder in @prompt.txt and send an inference request to openrouter to get back the translated version of the chapter text. Split the translated text by the same "\n\n" delimiter into a list of strings. This will be a function called `translate_chapter`
4. Call an updated version of `patch_panel` that takes a list of `Image` objects (defined in step 2) alongside the translated text from `translate_chapter` and puts the translated text into the proper spots in the image segments (it knows where to put the text by using a pointer through the list of strings). This function will return a list of `Image` objects that are the patched panels.

Notes:

- Special effects in bubbles that aren't text; instruct VLM to only parse text
- Font: Anime Ace
- To determine font size, default to some value, and if it's too big, search the largest value less than that default that works

Ideas for future improvement:

- Text orientation, e.g. some text bubbles are slanted
- Different bubble types have different fonts; emphasized text should have different styling (e.g. bold, italic) -> clustering model
- Batch GPU inferences for speed
- Train better bubble-detection model from ground up
- Handle missing glyphs in Anime Ace font

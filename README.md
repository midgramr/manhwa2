# Manhwa Translator

Given a link to a manhwa chapter on a supported website, this translator downloads the images the inroder, translates them, and outputs the translated chapter to patched/

## Notes

- Special effects in bubbles that aren't text; instruct VLM to only parse text
- Font: Anime Ace
- To determine font size, default to some value, and if it's too big, search the largest value less than that default that works

## Ideas for future improvement

- Text orientation, e.g. some text bubbles are slanted
- Different bubble types have different fonts; emphasized text should have different styling (e.g. bold, italic) -> clustering model
- Train better bubble-detection model from ground up
- Source material may split bubbles across images; could handle by patching images together
- Make into CLI tool
- Add different handling depending on manhwa domain

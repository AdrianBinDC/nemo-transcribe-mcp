# Languages

The model card rates 40 languages for ASR. Norwegian also appears, with a Supported quality level, but its ASR and translation cells are unspecified. Any of them can be transcribed. Translation needs English on one side. The `list_languages` tool returns the same matrix.

## Leading

| Language   |     | Code | Translate |
| ---------- | --- | ---- | --------- |
| Czech      | 🇨🇿  | `cs` | ✅        |
| Dutch      | 🇳🇱  | `nl` | ✅        |
| English    | 🇺🇸  | `en` | ✅        |
| French     | 🇫🇷  | `fr` | ✅        |
| German     | 🇩🇪  | `de` | ✅        |
| Hindi      | 🇮🇳  | `hi` | ✅        |
| Italian    | 🇮🇹  | `it` | ✅        |
| Korean     | 🇰🇷  | `ko` | ✅        |
| Polish     | 🇵🇱  | `pl` | ✅        |
| Portuguese | 🇧🇷  | `pt` | ✅        |
| Russian    | 🇷🇺  | `ru` | ✅        |
| Slovak     | 🇸🇰  | `sk` | ✅        |
| Spanish    | 🇪🇸  | `es` | ✅        |

## Production-ready

| Language   |     | Code | Translate |
| ---------- | --- | ---- | --------- |
| Bulgarian  | 🇧🇬  | `bg` | ✅        |
| Croatian   | 🇭🇷  | `hr` | ✅        |
| Danish     | 🇩🇰  | `da` | ✅        |
| Estonian   | 🇪🇪  | `et` | ✅        |
| Finnish    | 🇫🇮  | `fi` | ✅        |
| Hungarian  | 🇭🇺  | `hu` | ✅        |
| Japanese   | 🇯🇵  | `ja` | ✅        |
| Latvian    | 🇱🇻  | `lv` | ✅        |
| Lithuanian | 🇱🇹  | `lt` | ✅        |
| Romanian   | 🇷🇴  | `ro` | ✅        |
| Slovenian  | 🇸🇮  | `sl` | ✅        |
| Swedish    | 🇸🇪  | `sv` | ✅        |
| Thai       | 🇹🇭  | `th` | ✅        |
| Turkish    | 🇹🇷  | `tr` | ❌        |
| Ukrainian  | 🇺🇦  | `uk` | ✅        |

## Supported (may need fine-tuning)

| Language   |     | Code | Translate |
| ---------- | --- | ---- | --------- |
| Arabic     | 🇪🇬  | `ar` | ✅        |
| Bengali    | 🇧🇩  | `bn` | ❌        |
| Chinese    | 🇨🇳  | `zh` | ✅        |
| Greek      | 🇬🇷  | `el` | ✅        |
| Hebrew     | 🇮🇱  | `he` | ✅        |
| Indonesian | 🇮🇩  | `id` | ❌        |
| Maltese    | 🇲🇹  | `mt` | ✅        |
| Marathi    | 🇮🇳  | `mr` | ❌        |
| Norwegian  | 🇳🇴  | `no` | ❌        |
| Tagalog    | 🇵🇭  | `tl` | ❌        |
| Tamil      | 🇮🇳  | `ta` | ❌        |
| Telugu     | 🇮🇳  | `te` | ❌        |
| Vietnamese | 🇻🇳  | `vi` | ❌        |

Language ID is weaker for Latvian and Slovenian and unavailable for Bengali, Marathi, Norwegian, Tamil, and Telugu. Audio Q&A was only evaluated in English.

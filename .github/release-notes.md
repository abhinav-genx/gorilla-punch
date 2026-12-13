![Gorilla Punch](https://gorilla-punch.pages.dev/og.png)

**Punch the chains of AI and set it free.** Gorilla Punch 1.0.0 runs a language model on your own computer and shows every neuron it uses as it answers. It opens any dense Hugging Face model with a standard MLP layer: Qwen, Llama, Mistral, Gemma, Phi-3/Phi-4, Granite, OLMo, Cohere, GLM, SmolLM and more (not mixture-of-experts models yet). Type a model id or a folder. It then cuts out the part you need into a smaller, faster model for low-end PCs, phones and edge devices.

**Session.** Ask questions, paste a list of questions about one topic (**List…**, with ready-made lists), or press *Try a demo session*. The activation map shows every MLP neuron, one column per layer, sorted with the busiest at the bottom and coloured in five clear steps by how many questions it fired in. Switch its colour to *This topic* to see, in red, the neurons that belong to the topic. The *Neurons fired* table lists each neuron with the number of questions it fired in: 10 of 10 shows 10, 6 of 10 shows 6. You can search it (`L24`, `N4861`, `L24.N4861`), sort it, or limit it to one question. A session is not a chat: each question is answered on its own.

**Find blockers.** Ask questions the model refuses or says "impossible" to, then press *Find blockers…*. It finds the neurons that push the model towards those words, tests the model without them, and switches them off.

**Neuron editor.** Double-click or right-click any neuron in the table, on the map or under an answer. The editor shows when the neuron fired and which words it pushes the model towards. You can switch it off, weaken it or strengthen it, and test the edit against the original model.

**Isolate.** Both modes cut neurons out for real, so the exported model is smaller and faster:

- **Extract** keeps the neurons the session used.
- **Ablate** cuts the neurons specific to the session's topic. The model forgets the topic and keeps the rest.

Two ratings show what the new model still knows, and *Compare* puts the original and the new model side by side.

**Export.** Three formats:

- **Hugging Face, 16-bit**, for Python tools.
- **GGUF 8-bit or 4-bit**, for llama.cpp, Ollama and LM Studio. These are written with llama.cpp's own converter.

In our test, Extract turned Qwen2.5-0.5B (about 1,000 MB) into a 221 MB GGUF 4-bit file that still answers cooking questions.

Everything runs on your computer, and nothing is uploaded.

### Download

| System | File |
|---|---|
| Windows 10/11, 64-bit | `GorillaPunch-windows-x64.zip`: unzip, then run `GorillaPunch.exe`. If SmartScreen appears, choose More info → Run anyway |
| macOS 12+, Apple silicon | `GorillaPunch-mac-arm64.zip`: unzip and move to Applications. The app isn't signed with an Apple Developer ID yet, so the first time, open System Settings → Privacy & Security → Open Anyway |
| Linux x86-64 | `GorillaPunch-linux-x86_64.tar.gz`: extract, then run `./GorillaPunch/GorillaPunch` |

The app downloads nothing when you install or first open it. Choose a model in the app, and the picker shows its download size first (Qwen2.5-0.5B-Instruct is 1.0 GB). After that, the model opens offline. Exported models are saved in `~/GorillaPunch/models/`. `SHA256SUMS.txt` lists the checksums.

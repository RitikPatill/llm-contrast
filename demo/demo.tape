Output demo/demo.gif
Set FontSize 13
Set Width 1200
Set Height 600
Set Theme "Dracula"
Set Shell "bash"

Type "export LLM_BACKEND=anthropic"
Enter
Sleep 300ms
Type `python -m llm_contrast detect --question "Who invented the telephone?" --answer "The telephone was invented by Alexander Graham Bell in 1847 according to a 2021 Nature study by Dr. J. Smith et al."`
Enter
Sleep 8s
Type `python -m llm_contrast detect --question "Who wrote Hamlet?" --answer "Hamlet was written by William Shakespeare in 1603."`
Enter
Sleep 8s

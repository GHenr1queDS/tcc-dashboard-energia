import requests
from datetime import datetime

def gerar_lista_otimizada():
    url = "https://dados.ons.org.br/api/3/action/package_search?rows=150"
    
    # Cores ANSI (verde para sucesso, vermelho para erro)
    GREEN = "\033[92m"
    RED = "\033[91m"
    RESET = "\033[0m"

    print("A obter dados da API do ONS...")

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get("success"):
            datasets = sorted(data["result"]["results"], key=lambda x: x.get("title", ""))
            data_extracao = datetime.now().strftime("%d/%m/%Y")
            
            html_content = f'''<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <style>
        /* Define o tamanho exato da folha A4 */
        @page {{ size: A4 portrait; margin: 15mm; }}
        
        body {{ 
            font-family: 'Segoe UI', Arial, sans-serif; 
            font-size: 10.5pt; /* Fonte significativamente maior */
            color: #222; 
            /* Centraliza no monitor e impede que estique em telas ultrawide */
            margin: 20px auto; 
            max-width: 190mm; 
            line-height: 1.5;
        }}
        
        h1 {{ font-size: 18pt; margin: 0 0 5px 0; color: #004a8d; border-bottom: 2px solid #004a8d; padding-bottom: 5px; }}
        
        .header {{ margin-bottom: 20px; display: flex; justify-content: space-between; align-items: baseline; font-size: 10pt; color: #555; }}
        
        /* Reduzido para 2 colunas para dar espaço à fonte maior e evitar cortes */
        .container {{ 
            column-count: 2; 
            column-gap: 30px; 
        }}
        
        .item {{ 
            margin-bottom: 10px; 
            break-inside: avoid; 
            display: flex; 
            align-items: flex-start;
        }}
        
        .item a {{ 
            text-decoration: none; 
            color: #0056b3; 
            /* Permite quebra de linha normal para nomes compridos */
            white-space: normal;
        }}
        
        .item a:hover {{ text-decoration: underline; color: #003d82; }}
        .bullet {{ color: #004a8d; margin-right: 8px; font-weight: bold; font-size: 14pt; line-height: 0.8; }}
        
        /* Remove as margens de tela na hora de imprimir no PDF */
        @media print {{
            body {{ margin: 0; max-width: 100%; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Catálogo de Dados ONS</h1>
        <span>Extração: {data_extracao} | Total: {len(datasets)} itens</span>
    </div>
    <div class="container">
'''
            for ds in datasets:
                title = ds.get("title", "").strip()
                name = ds.get("name", "")
                # Limpa o texto mantendo o essencial
                title = title.replace("(Descontinuado)", "[DESC]").strip()
                link = f"https://dados.ons.org.br/dataset/{name}"
                
                html_content += f'        <div class="item"><span class="bullet">•</span><a href="{link}">{title}</a></div>\n'

            html_content += '''    </div>
</body>
</html>'''

            with open("gerar_ons_otimizado.html", "w", encoding="utf-8") as f:
                f.write(html_content)
            
            print(f"{GREEN}[SUCCESS]{RESET} Ficheiro 'gerar_ons_otimizado.html' gerado com os {len(datasets)} itens.")
        else:
            print(f"{RED}[ERROR]{RESET} Falha na resposta da API.")

    except Exception as e:
        print(f"{RED}[ERROR]{RESET} Erro na execução: {e}")

if __name__ == "__main__":
    gerar_lista_otimizada()
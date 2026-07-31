# iOS Object Recognizer

Aplicativo experimental em SwiftUI que usa a câmera do iPhone, Vision e um
modelo Core ML treinado pelo autor para reconhecer objetos em tempo real.

> SwiftUI camera app powered by Vision and a custom MobileNetV3 classifier
> converted from PyTorch to Core ML.

## O que o projeto demonstra

- captura de vídeo com `AVCaptureSession`;
- inferência em tempo real com Vision e Core ML;
- controle de frequência para evitar processar todos os frames;
- exibição de rótulos e níveis de confiança;
- suporte tanto a classificações quanto a modelos com bounding boxes;
- pipeline de treinamento PyTorch e exportação para `.mlpackage`.

O modelo incluído foi treinado como experimento para as classes **pessoa**,
**celular**, **caderno** e **garrafa**.

## Estrutura

```text
MLfinalProject/   App SwiftUI e modelo Core ML embarcado
training/         Treinamento MobileNetV3 e conversão PyTorch → Core ML
```

O conjunto original de fotografias não foi publicado. Isso reduz o tamanho do
repositório e evita distribuir imagens pessoais ou material de terceiros.

## Executando o aplicativo

1. Abra `MLfinalProject/MLfinalProject.xcodeproj` no Xcode.
2. Selecione uma equipe de assinatura no target do aplicativo.
3. Escolha um iPhone físico como destino.
4. Execute o projeto e permita o acesso à câmera.

O simulador do iOS não oferece uma experiência equivalente de câmera. O projeto
foi configurado para iOS 18.3 ou superior.

## Treinando seu próprio modelo

Use Python 3.11 e organize as imagens no padrão do `ImageFolder`:

```text
training/dataset/train/
├── caderno/
├── celular/
├── garrafa/
└── pessoa/
```

Depois execute:

```bash
cd training
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_to_coreml.py --data-dir dataset/train --epochs 15
```

O resultado será salvo em `training/outputs`. Para usá-lo no app, substitua
`PessoaCelularCadernoGarrafa.mlpackage` no projeto do Xcode.

## Estado do projeto

Protótipo acadêmico. A qualidade depende do tamanho e da diversidade do dataset;
o modelo incluído não deve ser tratado como um detector de produção. O app já
possui a infraestrutura para câmera e inferência, mas ainda pode evoluir em
avaliação, acessibilidade e tratamento de diferentes orientações do dispositivo.

## Autor

Rhuan Carlos Vieira Feitoza — projeto acadêmico de Machine Learning para iOS.

## Licença

Distribuído sob a licença MIT. Consulte [LICENSE](LICENSE).

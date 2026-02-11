// import {
//   mat4,
//   vec3,
// } from 'https://wgpu-matrix.org/dist/3.x/wgpu-matrix.module.js'
import { mat4, vec3 } from './wgpu-matrix.js'

export class AvionOrbitLight extends HTMLElement {
  constructor() {
    super()
    this.attachShadow({ mode: 'open' })
    this.shadowRoot.innerHTML = `
      <canvas id="gpu-canvas" style="width:100%;height:100%;display:block;"></canvas>
    `
  }

  async connectedCallback() {
    await this.init()
  }

  async init() {
    this.canvas = this.shadowRoot.getElementById('gpu-canvas')

    if (!navigator.gpu) {
      console.error('WebGPU nu este suportat')
      return
    }

    await this.setupGPU()
    await this.loadModel()
    this.setupScene()

    requestAnimationFrame(this.render)
  }

  /* ================= GPU ================= */

  async setupGPU() {
    const adapter = await navigator.gpu.requestAdapter()
    this.device = await adapter.requestDevice()

    this.context = this.canvas.getContext('webgpu')
    this.format = navigator.gpu.getPreferredCanvasFormat()

    const dpr = window.devicePixelRatio || 1
    const width = this.canvas.clientWidth * dpr
    const height = this.canvas.clientHeight * dpr

    this.canvas.width = width
    this.canvas.height = height

    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'premultiplied',
    })

    this.depthTexture = this.device.createTexture({
      size: [width, height],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })

    // 1. Textura de ADÂNCIME (Trebuie să aibă sampleCount: 4)
    this.depthTexture = this.device.createTexture({
      size: [width, height],
      sampleCount: 4, // <--- Aceasta este cheia
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })

    // 2. Textura MSAA (Culoare)
    this.msaaTexture = this.device.createTexture({
      size: [width, height],
      sampleCount: 4,
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })

    this.createPipeline()
  }

  createPipeline() {
    const shaderModule = this.device.createShaderModule({
      code: `
      struct Global {
        vp : mat4x4f,
        lightDir : vec4f,
      }

      struct Object {
        model : mat4x4f,
        color : vec4f,
      }

      @group(0) @binding(0) var<uniform> global : Global;
      @group(1) @binding(0) var<uniform> obj : Object;

      struct VSOut {
        @builtin(position) pos : vec4f,
        @location(0) color : vec4f,
      }

      @vertex
      fn vs_main(
        @location(0) pos : vec3f,
        @location(1) normal : vec3f
      ) -> VSOut {
        var out : VSOut;

        let worldPos = obj.model * vec4f(pos, 1.0);
        out.pos = global.vp * worldPos;

        let n = normalize((obj.model * vec4f(normal, 0.0)).xyz);
        let l = normalize(global.lightDir.xyz);

        let light = max(dot(n, l), 0.0);
        let intensity = 0.8 + light * 0.2 ; // mai vizibil

        out.color = vec4f(obj.color.rgb * intensity, 1);
        return out;
      }

      @fragment
      fn fs_main(@location(0) color : vec4f) -> @location(0) vec4f {
        return color;
      }
      `,
    })

    this.pipeline = this.device.createRenderPipeline({
      layout: 'auto',
      multisample: {
        count: 4, // Activează 4x MSAA
      },
      vertex: {
        module: shaderModule,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 24,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
            ],
          },
        ],
      },
      fragment: {
        module: shaderModule,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'back',
      },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    })

    this.globalBuf = this.device.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })

    this.objectBuf = this.device.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })

    this.globalBG = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.globalBuf } }],
    })

    this.objectBG = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(1),
      entries: [{ binding: 0, resource: { buffer: this.objectBuf } }],
    })
  }

  /* ================= MODEL ================= */

  async loadModel() {
    const gltf = await (await fetch('./images/avion_comprim.gltf')).json()
    const bin = await (
      await fetch(`./images/${gltf.buffers[0].uri}`)
    ).arrayBuffer()

    this.parts = []

    const getVec3 = (idx) => {
      const acc = gltf.accessors[idx]
      const view = gltf.bufferViews[acc.bufferView]
      return new Float32Array(
        bin,
        (view.byteOffset || 0) + (acc.byteOffset || 0),
        acc.count * 3
      )
    }

    gltf.meshes.forEach((mesh) => {
      mesh.primitives.forEach((p) => {
        const pos = getVec3(p.attributes.POSITION)
        const nor = getVec3(p.attributes.NORMAL)

        const vertexData = new Float32Array((pos.length / 3) * 6)

        for (let i = 0; i < pos.length / 3; i++) {
          const vi = i * 6
          const pi = i * 3

          vertexData[vi] = pos[pi]
          vertexData[vi + 1] = pos[pi + 1]
          vertexData[vi + 2] = pos[pi + 2]

          vertexData[vi + 3] = nor[pi]
          vertexData[vi + 4] = nor[pi + 1]
          vertexData[vi + 5] = nor[pi + 2]
        }

        const vBuf = this.device.createBuffer({
          size: vertexData.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        })
        this.device.queue.writeBuffer(vBuf, 0, vertexData)

        const acc = gltf.accessors[p.indices]
        const view = gltf.bufferViews[acc.bufferView]
        const indexFormat = acc.componentType === 5125 ? 'uint32' : 'uint16'

        const indexData =
          indexFormat === 'uint32'
            ? new Uint32Array(
                bin,
                (view.byteOffset || 0) + (acc.byteOffset || 0),
                acc.count
              )
            : new Uint16Array(
                bin,
                (view.byteOffset || 0) + (acc.byteOffset || 0),
                acc.count
              )

        const iBuf = this.device.createBuffer({
          size: indexData.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        })
        this.device.queue.writeBuffer(iBuf, 0, indexData)

        this.parts.push({
          vBuf,
          iBuf,
          count: acc.count,
          indexFormat,
        })
      })
    })
  }

  /* ================= SCENE ================= */

  setupScene() {
    this.orbitAngle = 0
    this.orbitRadius = 8

    // camera fixă
    const eye = vec3.fromValues(0, 10, 18)
    const view = mat4.lookAt(
      eye,
      vec3.fromValues(0, 0, 0),
      vec3.fromValues(0, 1, 0)
    )
    this.proj = mat4.perspective(
      Math.PI / 4,
      this.canvas.width / this.canvas.height,
      0.1,
      500
    )
    this.vp = mat4.multiply(this.proj, view)

    // direcția luminii normalizată
    const lightDir = vec3.normalize(vec3.fromValues(1, 2, 1))

    this.device.queue.writeBuffer(this.globalBuf, 0, this.vp)
    this.device.queue.writeBuffer(
      this.globalBuf,
      64,
      new Float32Array([lightDir[0], lightDir[1], lightDir[2], 0])
    )

    // Pre-alocăm array-urile pentru a nu crea obiecte noi în render loop
    this.modelData = new Float32Array(16) // Pentru matricea model
    this.colorData = new Float32Array([0.9, 1, 1, 1]) // Culoarea avionului

    // Pre-calculăm corecția modelului (nu se schimbă niciodată)
    this.modelCorrection = mat4.rotationX(Math.PI / 2)
  }

  /* ================= UPDATE ORBIT ================= */

  updateOrbit() {
    this.orbitAngle -= 0.01

    const x = Math.cos(this.orbitAngle) * this.orbitRadius
    const z = Math.sin(this.orbitAngle) * this.orbitRadius
    const y = 2

    // Refolosim o matrice temporară pentru calcule (mat4.create() doar o dată în constructor)
    if (!this.tempMat) this.tempMat = mat4.create()

    // 1. Calculăm poziția și rotația de orbită direct
    mat4.translation([x, y, z], this.tempMat)
    mat4.rotateY(this.tempMat, -this.orbitAngle + Math.PI, this.tempMat)

    // 2. Combinăm cu corecția pre-calculată
    // Rezultatul merge direct în this.modelData (care este un Float32Array vizibil de wgpu-matrix)
    mat4.multiply(this.tempMat, this.modelCorrection, this.modelData)

    // 3. Trimitem datele către GPU
    // Folosim direct array-ul pre-alocat
    this.device.queue.writeBuffer(this.objectBuf, 0, this.modelData)

    // Culoarea o trimitem doar dacă se schimbă, sau folosim array-ul pre-alocat
    // offset-ul 64 corespunde structurii tale din shader (mat4 are 64 bytes)
    this.device.queue.writeBuffer(this.objectBuf, 64, this.colorData)
  }

  /* ================= RENDER LOOP ================= */

  render = () => {
    this.updateOrbit()

    const encoder = this.device.createCommandEncoder()

    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.msaaTexture.createView(), // Randăm aici
          resolveTarget: this.context.getCurrentTexture().createView(), // Rezultatul netezit merge aici
          clearValue: { r: 0.1, g: 0.8, b: 0.8, a: 1 },
          loadOp: 'clear',
          storeOp: 'discard', // Nu avem nevoie de datele brute după resolve
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    })

    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, this.globalBG)
    pass.setBindGroup(1, this.objectBG)

    for (const p of this.parts) {
      pass.setVertexBuffer(0, p.vBuf)
      pass.setIndexBuffer(p.iBuf, p.indexFormat)
      pass.drawIndexed(p.count)
    }

    pass.end()
    this.device.queue.submit([encoder.finish()])

    requestAnimationFrame(this.render)
  }
}

customElements.define('avion-orbit', AvionOrbitLight)

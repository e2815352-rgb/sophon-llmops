"""
wsgi - Web 项目启动入口

Author: 艾力
Version: 0.0.1
"""
from app import create_app

app = create_app()

if __name__ == '__main__':
    # 注意: 下面运行服务的方式仅供测试使用! 生产环境请使用 gunicorn / waitress
    # 工业级部署绝对不要把 Gunicorn 或 Waitress 直接暴露给外网, 前面要有 Nginx
    # gunicorn -w 4 -b 0.0.0.0:8000 - wsgi:app
    # 如果模型加载需要较长的时间, 可以使用延迟加载或 -t 参数来增加启动时间
    # host='0.0.0.0': 监听所有网卡,局域网内其他机器可用 http://<本机IP>:5000 访问
    # use_reloader=False: 关闭文件自动重载,避免加载模型时误触发重启导致连接中断
    # threaded=True: 开发服务多线程,两个版本模型懒加载期间不阻塞其它请求
    app.run(host='0.0.0.0', port=5000, threaded=True, use_reloader=False)
